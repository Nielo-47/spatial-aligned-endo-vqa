import gc

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
from swift import Swift
import os
import torch
import numpy as np
from contextlib import contextmanager
from typing import Any
from config import paths
from core.attention import extract_inference_heatmap


class Model:
    def __init__(
        self,
        base_model_path,
        adapter_path=None,
        name="base",
        attn_implementation="eager",
        quantize=True,
    ):
        self.base_model_path = base_model_path
        self.adapter_path = adapter_path
        self.name = name
        self.attn_implementation = attn_implementation
        self.quantize = quantize

        self.model, self.processor = self.load_model_and_processor()

    def load_model_and_processor(self):
        kwargs = {}
        if self.quantize:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.base_model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=self.attn_implementation,
            **kwargs,
        )

        processor = AutoProcessor.from_pretrained(
            self.base_model_path,
            local_files_only=True,
        )

        if self.adapter_path is not None:
            model = Swift.from_pretrained(model, self.adapter_path, adapter_name=self.name)

        return model, processor

    def _process_raw_inputs(self, messages):
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        return inputs

    def _extract_attention_heatmap(self, outputs, inputs):
        image_pad_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        vision_indices = (inputs["input_ids"][0] == image_pad_id).nonzero(as_tuple=True)[0]
        if len(vision_indices) > 0 and "image_grid_thw" in inputs:
            start_idx = vision_indices[0].item()
            end_idx = vision_indices[-1].item() + 1
            t, h, w = inputs["image_grid_thw"][0].tolist()
            token_h, token_w = h // 2, w // 2
            heatmap = extract_inference_heatmap(
                attentions=outputs.attentions,
                start_idx=start_idx,
                end_idx=end_idx,
                token_h=token_h,
                token_w=token_w,
            )
            return heatmap
        return None

    def generate_answer(
        self,
        messages,
        max_new_tokens=128,
        output_attentions=None,
    ) -> tuple[str, np.ndarray | None]:
        inputs = self._process_raw_inputs(messages)
        if output_attentions is None:
            output_attentions = self.attn_implementation == "eager"

        with torch.no_grad():
            outputs: Any = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                output_attentions=output_attentions,
                return_dict_in_generate=True,
                repetition_penalty=1.05,
                do_sample=False,
            )

        generated_ids = outputs.sequences
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        answer = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        heatmap = None
        if output_attentions and outputs.attentions is not None:
            heatmap = self._extract_attention_heatmap(outputs, inputs)

        return answer, heatmap

    def unload(self):
        del self.model
        del self.processor
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def cleanup_model(*models):
    for m in models:
        if m is not None:
            del m
    gc.collect()
    torch.cuda.empty_cache()


@contextmanager
def model_wrap(
    adapter_path: str | None = None,
    name: str = "base",
    attn: str = "eager",
    quantize: bool = True,
):
    """Build a Model for the block and tear it down however the block exits."""
    wrapper = Model(
        paths.BASE_MODEL,
        adapter_path=adapter_path,
        name=name,
        attn_implementation=attn,
        quantize=quantize,
    )
    try:
        yield wrapper
    finally:
        wrapper.unload()
        cleanup_model(wrapper)
