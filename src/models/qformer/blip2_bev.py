import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from transformers import (
    Blip2Config,
    Blip2QFormerModel,
    AutoModelForCausalLM,
    Blip2PreTrainedModel,
    GenerationMixin,
)

from transformers.utils import ModelOutput
from dataclasses import dataclass
import logging
from typing import Optional, Union, Tuple, Any

logger = logging.getLogger(__name__)


@dataclass
class Blip2ForConditionalGenerationModelOutput(ModelOutput):
    """
    Class defining the outputs of [`Blip2ForConditionalGeneration`].

    Args:
        loss (`torch.FloatTensor`, *optional*, returned when `labels` is provided, `torch.FloatTensor` of shape `(1,)`):
            Language modeling loss from the language model.
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head of the language model.
        vision_outputs (`BaseModelOutputWithPooling`):
            Outputs of the vision encoder.
        qformer_outputs (`BaseModelOutputWithPoolingAndCrossAttentions`):
            Outputs of the Q-Former (Querying Transformer).
        language_model_outputs (`CausalLMOutputWithPast` or `Seq2SeqLMOutput`):
            Outputs of the language model.
    """

    loss: Optional[Tuple[torch.FloatTensor]] = None
    logits: Optional[Tuple[torch.FloatTensor]] = None
    vision_outputs: Optional[torch.FloatTensor] = None
    qformer_outputs: Optional[Tuple[torch.FloatTensor]] = None
    language_model_outputs: Optional[Tuple[torch.FloatTensor]] = None

    def to_tuple(self) -> Tuple[Any]:
        return tuple(
            (
                self[k]
                if k
                not in ["vision_outputs", "qformer_outputs", "language_model_outputs"]
                else getattr(self, k).to_tuple()
            )
            for k in self.keys()
        )


class Blip2BEV(Blip2PreTrainedModel, GenerationMixin):

    def __init__(self, config: Blip2Config):
        super().__init__(config)

        self.query_tokens = nn.Parameter(
            torch.zeros(1, config.num_query_tokens, config.qformer_config.hidden_size)
        )
        self.qformer = Blip2QFormerModel(config.qformer_config)

        self.bev_dimension = config.bev_dimension
        # project bev into smaller bert encoder
        self.bev_projection = nn.Linear(
            self.bev_dimension, config.qformer_config.encoder_hidden_size
        )
        self.language_projection = nn.Linear(
            config.qformer_config.hidden_size, config.text_config.hidden_size
        )

        language_model = AutoModelForCausalLM.from_pretrained(
            config.text_config._name_or_path
        )
        if language_model._tied_weights_keys is not None:
            self._tied_weights_keys = [
                f"language_model.{k}" for k in language_model._tied_weights_keys
            ]

        self.language_model = language_model

        self.post_init()

    def _tie_weights(self):
        if not self.config.use_decoder_only_language_model:
            self.language_model.encoder.embed_tokens = self.language_model.shared
            self.language_model.decoder.embed_tokens = self.language_model.shared

    def reshape_project_bev(self, batch_size, preprocessed_bev):
        # adjust bev_embeds dimensions for qformer
        bev_embeds = preprocessed_bev.reshape((batch_size, -1, self.bev_dimension))
        bev_embeds = self.bev_projection(bev_embeds)

        return bev_embeds

    def _preprocess_accelerate(self):
        r"""
        Some pre-processing hacks to make the model `accelerate` compatible. Check
        https://github.com/huggingface/transformers/pull/21707 for more details.
        """
        hf_device_map = self.hf_device_map

        if (
            len(hf_device_map) > 1
            and "language_model" not in hf_device_map
            and torch.cuda.device_count() > 1
        ):
            # warn users about unexpected behavior when using multi-GPU + BLIP-2 + `accelerate`.
            logger.warning(
                "The `language_model` is not in the `hf_device_map` dictionary and you are running your script"
                " in a multi-GPU environment. this may lead to unexpected behavior when using `accelerate`."
                " Please pass a `device_map` that contains `language_model` to remove this warning."
                " Please refer to https://github.com/huggingface/blog/blob/main/accelerate-large-models.md for"
                " more details on creating a `device_map` for large models.",
            )

        if hasattr(self.language_model, "_hf_hook"):
            self.language_model._hf_hook.io_same_device = (
                True  # For `generate` compatibility
            )

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    @torch.no_grad()
    def generate(
        self,
        bev_embeds: torch.FloatTensor,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        interpolate_pos_encoding: bool = False,
        **generate_kwargs,
    ) -> torch.LongTensor:
        """
        Overrides `generate` function to be able to use the model as a conditional generator.

        Args:
            bev_embeds (`torch.FloatTensor` of shape (batch_size, num_channels, height * width)):
                currently processed bev maps TODO point cloud and image
            input_ids (`torch.LongTensor` of shape (batch_size, sequence_length), *optional*):
                TODO Question as a prompt for the generation of ranked behavior plan.
            attention_mask (`torch.LongTensor` of shape (batch_size, sequence_length), *optional*):
                Mask to avoid performing attention on padding token indices

        Returns:
            captions (list): A list of strings of length batch_size * num_captions.
        """
        if hasattr(self, "hf_device_map"):
            # preprocess for `accelerate`
            self._preprocess_accelerate()

        batch_size = bev_embeds.shape[0]
        if bev_embeds.ndim != 4:
            batch_size = 1

        bev_embeds = self.reshape_project_bev(
            batch_size=batch_size, preprocessed_bev=bev_embeds
        )
        vision_attention_mask = torch.ones(
            bev_embeds.size()[:-1], dtype=torch.long, device=bev_embeds.device
        )

        query_tokens = self.query_tokens.expand(batch_size, -1, -1)
        query_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=bev_embeds,
            encoder_attention_mask=vision_attention_mask,
            return_dict=True,
        )
        query_output = query_outputs.last_hidden_state

        # project extracted queries into LLM space
        language_model_inputs = self.language_projection(query_output)

        inputs_embeds = self.get_input_embeddings()(input_ids)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        # if the model already has "image_token_index" then the input is expanded to account for image embeds otherwise we expand manually by concatenating
        if getattr(self.config, "image_token_index", None) is not None:
            special_image_mask = (
                (input_ids == self.config.image_token_index)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
            )
            inputs_embeds[special_image_mask] = language_model_inputs.flatten()

        outputs = self.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **generate_kwargs,
        )
        return outputs

    def forward(
        self,
        bev_embeds: torch.FloatTensor,
        input_ids: torch.FloatTensor,
        attention_mask: Optional[torch.LongTensor] = None,
        decoder_input_ids: Optional[torch.LongTensor] = None,
        decoder_attention_mask: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        labels: Optional[torch.LongTensor] = None,
        return_dict: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
    ) -> Union[Tuple, Blip2ForConditionalGenerationModelOutput]:
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # bev_embeds [batch_size, stacked_layers, 512, 32400]
        batch_size = bev_embeds.shape[0]
        bev_embeds = self.reshape_project_bev(
            batch_size=batch_size, preprocessed_bev=bev_embeds
        )
        
        vision_attention_mask = torch.ones(
            bev_embeds.size()[:-1], dtype=torch.long, device=bev_embeds.device
        )

        query_tokens = self.query_tokens.expand(bev_embeds.shape[0], -1, -1)
        query_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=bev_embeds,
            encoder_attention_mask=vision_attention_mask,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        query_output = query_outputs[0]

        language_model_inputs = self.language_projection(query_output)
 
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        # if the model already has "image_token_index" then the input is expanded to account for image embeds otherwise we expand manually by concatenating
        if getattr(self.config, "image_token_index", None) is not None:
            special_image_mask = (
                (input_ids == self.config.image_token_index)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
            )
            language_model_inputs = language_model_inputs.to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                special_image_mask, language_model_inputs
            )

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        logits = outputs.logits
        if labels is not None and outputs.loss is None:
            loss_fct = CrossEntropyLoss(reduction="mean")
            loss = loss_fct(
                logits.view(-1, self.config.text_config.vocab_size),
                labels.reshape(-1),
            )
        else:
            loss = outputs.loss

        if not return_dict:
            output = (logits, query_outputs, outputs)
            return ((loss,) + output) if loss is not None else output

        return Blip2ForConditionalGenerationModelOutput(
            loss=loss,
            logits=logits,
            qformer_outputs=query_outputs,
            language_model_outputs=outputs,
        )