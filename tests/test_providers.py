import base64
import io
import json

import pytest

from imagegen_agent.image_providers import ImageRequest, NovaCanvasProvider, SD35Provider, StyleGuideProvider
from imagegen_agent.schemas import ImageBlocked


class FakeBedrock:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def invoke_model(self, **kw):
        self.calls.append(kw)
        return {"body": io.BytesIO(json.dumps(self.reply).encode())}


PNG_B64 = base64.b64encode(b"\x89PNGfake").decode()


def test_style_guide_payload_and_decode():
    client = FakeBedrock({"images": [PNG_B64], "seeds": [123], "finish_reasons": [None]})
    p = StyleGuideProvider("us.stability.stable-image-style-guide-v1:0", "us-west-2", client=client)
    out = p.generate(ImageRequest("a cat", "blurry", "16:9", seed=5, fidelity=0.73, style_image=b"jpg"))
    assert out.png == b"\x89PNGfake" and out.seed == 123
    payload = json.loads(client.calls[0]["body"])
    assert client.calls[0]["modelId"] == "us.stability.stable-image-style-guide-v1:0"
    assert payload == {"prompt": "a cat", "negative_prompt": "blurry", "image": base64.b64encode(b"jpg").decode(),
                       "aspect_ratio": "16:9", "fidelity": 0.73, "output_format": "png", "seed": 5}


def test_style_guide_needs_reference():
    p = StyleGuideProvider("m", "us-west-2", client=FakeBedrock({}))
    with pytest.raises(ValueError):
        p.generate(ImageRequest("a cat", ""))


def test_safety_filter_raises_blocked():
    client = FakeBedrock({"images": [""], "seeds": [1], "finish_reasons": ["Filter reason: prompt"]})
    with pytest.raises(ImageBlocked, match="Filter reason"):
        SD35Provider("m", "us-west-2", client=client).generate(ImageRequest("x", ""))


def test_sd35_is_text_to_image():
    client = FakeBedrock({"images": [PNG_B64], "seeds": [9], "finish_reasons": [None]})
    SD35Provider("m", "us-west-2", client=client).generate(ImageRequest("x", "y"))
    assert json.loads(client.calls[0]["body"])["mode"] == "text-to-image"


def test_nova_canvas_shape():
    client = FakeBedrock({"images": [PNG_B64]})
    out = NovaCanvasProvider("amazon.nova-canvas-v1:0", "us-west-2", client=client).generate(
        ImageRequest("x", "y", "9:16", seed=3))
    body = json.loads(client.calls[0]["body"])
    assert body["taskType"] == "TEXT_IMAGE"
    assert body["textToImageParams"] == {"text": "x", "negativeText": "y"}
    assert (body["imageGenerationConfig"]["width"], body["imageGenerationConfig"]["height"]) == (720, 1280)
    assert out.seed == 3
