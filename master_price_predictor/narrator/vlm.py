"""Local, deterministic SmolVLM inference."""
class LocalVLM:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        torch.set_num_threads(4)
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {"longest_edge": 256}
        self.processor.image_processor.max_image_size = {"longest_edge": 256}
        self.processor.image_seq_len = 16
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
        ).eval()

    def generate(self, prompts, max_tokens, images=None):
        formatted = []
        for prompt in prompts:
            content = [{"type": "image"}] if images is not None else []
            messages = [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]
            formatted.append(self.processor.apply_chat_template(messages, add_generation_prompt=True))
        inputs = self.processor(text=formatted, images=images, padding=True, return_tensors="pt")
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        return self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
