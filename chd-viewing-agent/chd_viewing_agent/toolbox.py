# 2026-11-29 | GPT-6 / 先心agent项目助手1 | CLI、MCP与后端共用工具
import inspect
from typing import get_type_hints

from pydantic import ConfigDict, create_model

from .geometry import centerline, components, contact, orthogonal_section
from .rendering import get_volume_overview, render_cpr, render_local_zoom_strip, render_slice_view

TOOLS = {
    "get_volume_overview": (get_volume_overview, "全心结构、五层轴位全景及物理比例冠位/矢状位图，先执行此工具"),
    "render_slice_view": (render_slice_view, "指定原生体素平面与层号的物理比例原图，可开关轮廓"),
    "inspect_interface_contact": (contact, "6邻域掩膜接触面；不能单独用于PDA或其他疾病判断"),
    "render_local_zoom_strip": (render_local_zoom_strip, "异常点五层局部图，上排原图、下排轮廓，返回相对血池对比度"),
    "components": (components, "结构掩膜6连通分量数；疾病需要全路径原图核实"),
    "centerline": (centerline, "指定结构与两个端点的局部骨架最短路径"),
    "orthogonal_section": (orthogonal_section, "指定中心与切向量的毫米正交管腔面积和等效口径"),
    "render_cpr": (render_cpr, "沿已提供局部路径采样CPR原图、轮廓和独立掩膜"),
}


def argument_model(name):
    function = TOOLS[name][0]
    hints = get_type_hints(function)
    fields = {n: (hints[n], ... if p.default is inspect.Parameter.empty else p.default)
              for n, p in inspect.signature(function).parameters.items() if n != "vol"}
    return create_model(name + "Arguments", __config__=ConfigDict(extra="forbid", allow_inf_nan=False), **fields)


def tool_schemas():
    result = [{"type": "function", "function": {"name": name, "description": description,
               "parameters": argument_model(name).model_json_schema()}} for name, (_, description) in TOOLS.items()]
    from .ledger import Submission

    result.append({"type": "function", "function": {"name": "submit_diagnosis",
                  "description": "提交最终诊断：overall_status、diagnoses（NO_ABNORMALITY或18类异常）、证据与确定性；兼容judgments四态格式",
                  "parameters": Submission.model_json_schema()}})
    result.append({"type": "function", "function": {"name": "stop_inspection", "description": "完成最少轮次后主动结束探索；随后仅根据已有证据提交最终判断",
        "parameters": {"type": "object", "additionalProperties": False, "properties": {"reason": {"type": "string", "enum": ["no_more_useful_info"]}}, "required": ["reason"]}}})
    return result


def dispatch(vol, name, arguments):
    function = TOOLS[name][0]
    args = argument_model(name).model_validate(arguments).model_dump()
    return vol.cached(name, args, lambda: function(vol, **args))


def images_in(result):
    if isinstance(result, dict):
        for key, value in result.items():
            if key == "image_base64":
                yield value
            else:
                yield from images_in(value)
    elif isinstance(result, list):
        for item in result:
            yield from images_in(item)


def without_images(result):
    if isinstance(result, dict):
        return {k: without_images(v) for k, v in result.items() if k != "image_base64"}
    if isinstance(result, list):
        return [without_images(v) for v in result]
    return result
