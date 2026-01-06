import torch
from transformers import CLIPModel, CLIPProcessor
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CLIPOnnxConverter:
    """Exports CLIP model to ONNX for projected features and applies INT8 quantization."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model_name = model_name
        self.output_dir = Path("./models")
        self.output_dir.mkdir(exist_ok=True)

    def export_and_quantize(self):
        """Main pipeline for export and quantization."""
        logger.info(f"Loading CLIP model: {self.model_name}")
        model = CLIPModel.from_pretrained(self.model_name)
        processor = CLIPProcessor.from_pretrained(self.model_name)
        model.eval()

        # Vision Model Export (Projected features)
        vision_path = self.output_dir / "clip_vision.onnx"
        self._export_vision_model(model, processor, vision_path)
        
        # Text Model Export (Projected features)
        text_path = self.output_dir / "clip_text.onnx"
        self._export_text_model(model, processor, text_path)

        # Quantize
        # logger.info("Starting quantization to INT8...")
        # self._quantize(vision_path, self.output_dir / "clip_vision_int8.onnx")
        # self._quantize(text_path, self.output_dir / "clip_text_int8.onnx")
        
        logger.info("Model conversion completed (Unquantized versions).")

    def _export_vision_model(self, model, processor, output_path):
        logger.info(f"Exporting Vision Model to {output_path}")
        dummy_input = torch.randn(1, 3, 224, 224)
        
        class VisionWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.vision_model = model.vision_model
                self.visual_projection = model.visual_projection
            def forward(self, pixel_values):
                vision_outputs = self.vision_model(pixel_values=pixel_values)
                pooled_output = vision_outputs[1]
                image_features = self.visual_projection(pooled_output)
                return image_features

        wrapper = VisionWrapper(model)
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(output_path),
            input_names=['pixel_values'],
            output_names=['image_features'],
            dynamic_axes={
                'pixel_values': {0: 'batch_size'},
                'image_features': {0: 'batch_size'}
            },
            opset_version=14
        )

    def _export_text_model(self, model, processor, output_path):
        logger.info(f"Exporting Text Model to {output_path}")
        dummy_input = processor(text=["a person"], return_tensors="pt")
        
        class TextWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.text_model = model.text_model
                self.text_projection = model.text_projection
            def forward(self, input_ids, attention_mask):
                text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
                pooled_output = text_outputs[1]
                text_features = self.text_projection(pooled_output)
                return text_features

        wrapper = TextWrapper(model)
        torch.onnx.export(
            wrapper,
            (dummy_input['input_ids'], dummy_input['attention_mask']),
            str(output_path),
            input_names=['input_ids', 'attention_mask'],
            output_names=['text_features'],
            dynamic_axes={
                'input_ids': {0: 'batch_size', 1: 'sequence_length'},
                'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
                'text_features': {0: 'batch_size'}
            },
            opset_version=14
        )

    def _quantize(self, model_path: Path, output_path: Path):
        logger.info(f"Quantizing {model_path} -> {output_path}")
        quantize_dynamic(
            model_input=str(model_path),
            model_output=str(output_path),
            weight_type=QuantType.QInt8
        )

if __name__ == "__main__":
    converter = CLIPOnnxConverter()
    converter.export_and_quantize()
