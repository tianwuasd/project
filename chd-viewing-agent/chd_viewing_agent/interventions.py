# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 真实观察图像的忠实度干预
import base64
import hashlib
import io

from PIL import Image, ImageDraw


def intervene(result, condition: str, boxes: dict | None = None):
    if condition not in {"blank", "occlude", "shuffle"}:
        raise ValueError("干预必须为blank、occlude或shuffle")
    if condition == "occlude" and not boxes:
        raise ValueError("遮挡实验需要预先冻结的view_hash到像素框映射")
    if isinstance(result, list):
        return [intervene(v, condition, boxes) for v in result]
    if not isinstance(result, dict):
        return result
    output = {k: intervene(v, condition, boxes) for k, v in result.items()}
    if "image_base64" not in output:
        return output
    image = Image.open(io.BytesIO(base64.b64decode(output["image_base64"]))).convert("RGB")
    if condition == "blank":
        image.paste((0, 0, 0), (0, 0, image.width, image.height))
    elif condition == "occlude" and output["view_hash"] in boxes:
        for box in boxes[output["view_hash"]]:
            if len(box) != 4 or not 0 <= box[0] < box[2] <= image.width or not 0 <= box[1] < box[3] <= image.height:
                raise ValueError("遮挡像素框越界")
            ImageDraw.Draw(image).rectangle(tuple(box), fill="black")
    elif condition == "shuffle":
        if output.get("tool") != "render_local_zoom_strip":
            return output
        count = len(output["axial_slices"])
        height = image.height // count
        tiles = [image.crop((0, i * height + 18, image.width, (i + 1) * height - 18)) for i in range(count)]
        for i, tile in enumerate(tiles[::-1]):
            image.paste(tile, (0, i * height + 18))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    data = stream.getvalue()
    output["image_base64"] = base64.b64encode(data).decode("ascii")
    output["view_hash"] = hashlib.sha256(data).hexdigest()
    output["png_bytes_len"] = len(data)
    return output
