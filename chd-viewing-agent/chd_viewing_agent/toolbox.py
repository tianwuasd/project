# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 默认五项高层工具及显式专家原子工具
import inspect
from typing import get_type_hints
from pydantic import ConfigDict, create_model

from .inspection import look_whole_heart, check_connection, check_vessel, view_slice, canonical_pair
from .geometry import contact, components, centerline, orthogonal_section, measure_chamber_balance, measure_outflow_topology, analyze_aortic_arch, count_superior_venous_trunks, coronary_root_check
from .rendering import get_volume_overview, render_slice_view, render_local_zoom_strip, render_cpr

TOOLS = {
    "look_whole_heart": (look_whole_heart, "先浏览全心统计、自动调窗的五层轴位/冠位/矢状位图及排序线索hints，无参数"),
    "check_connection": (check_connection, "一键检查结构连接：接触/最近邻、位置及五层局部原图轮廓，自动复用缓存"),
    "check_vessel": (check_vessel, "一键检查血管分量、主轴正交最窄/参考管径及关键图；弓段和侧别来源分别说明"),
    "view_slice": (view_slice, "按层号或结构名查看指定平面自适应物理比例切片，可开关轮廓"),
}
EXPERT_TOOLS = {
    "get_volume_overview": (get_volume_overview, "专家原子工具：全心概览"),
    "render_slice_view": (render_slice_view, "专家原子工具：显式渲染单层"),
    "inspect_interface_contact": (contact, "专家原子工具：掩膜接触，不能单独证明疾病"),
    "render_local_zoom_strip": (render_local_zoom_strip, "专家原子工具：局部五层原图和轮廓"),
    "components": (components, "专家原子工具：6连通分量"),
    "centerline": (centerline, "专家原子工具：指定端点骨架路径"),
    "orthogonal_section": (orthogonal_section, "专家原子工具：指定中心和切向量正交截面"),
    "render_cpr": (render_cpr, "专家原子工具：指定路径CPR"),
    "measure_chamber_balance": (measure_chamber_balance, "专家原子工具：心腔比例与房室矩阵"),
    "measure_outflow_topology": (measure_outflow_topology, "专家原子工具：起源接触与指定路径管径"),
    "analyze_aortic_arch": (analyze_aortic_arch, "专家原子工具：显式弓段定位"),
    "count_superior_venous_trunks": (count_superior_venous_trunks, "专家原子工具：SVC主干"),
    "coronary_root_check": (coronary_root_check, "专家原子工具：专项冠脉输入及观察"),
}


def available_tools(expert_tools=False, ct_only=False, segmentation_enabled=False):
    from .seg_workers.tools import TOOLS as seg_tools
    additions = seg_tools if segmentation_enabled else {}
    if ct_only:
        if expert_tools:
            raise PermissionError("CT只读推理不暴露标签几何或标签渲染原子工具")
        from .ct_only import TOOLS as ct_tools

        return {**ct_tools, **additions}
    return {**TOOLS, **additions, **(EXPERT_TOOLS if expert_tools else {})}


def argument_model(name, expert_tools=False, ct_only=False, segmentation_enabled=False):
    functions = available_tools(expert_tools, ct_only, segmentation_enabled)
    if name not in functions:
        raise ValueError("工具不在当前协议中；底层原子工具需要显式--expert-tools")
    function = functions[name][0]
    hints = get_type_hints(function, include_extras=True)
    fields = {n: (hints[n], ... if p.default is inspect.Parameter.empty else p.default)
        for n, p in inspect.signature(function).parameters.items() if n != "vol"}
    return create_model(name + "Arguments", __config__=ConfigDict(extra="forbid", allow_inf_nan=False), **fields)


def tool_schemas(expert_tools=False, ct_only=False, segmentation_enabled=False):
    from .diagnosis import PrototypeSubmission
    schemas = [{"type": "function", "function": {"name": name, "description": description,
        "parameters": argument_model(name, expert_tools, ct_only, segmentation_enabled).model_json_schema()}} for name, (_, description) in available_tools(expert_tools, ct_only, segmentation_enabled).items()]
    schemas.append({"type": "function", "function": {"name": "finish_diagnosis", "description": "完成核查、无新信息或预算结束时直接提交NO_ABNORMALITY或18类异常，附真实EV与未校准确定性", "parameters": PrototypeSubmission.model_json_schema()}})
    return schemas


def dispatch(vol, name, arguments, expert_tools=False):
    ct_only = getattr(vol, "ct_only", False)
    segmentation_enabled = hasattr(vol, "segmentation")
    args = argument_model(name, expert_tools, ct_only, segmentation_enabled).model_validate(arguments).model_dump(mode="python")
    if name in {"check_connection", "inspect_interface_contact"}:
        args["struct_a"], args["struct_b"] = canonical_pair(args["struct_a"], args["struct_b"])
    function = available_tools(expert_tools, ct_only, segmentation_enabled)[name][0]
    if name in {"segment_with_voxtell", "refine_with_medsam3", "iterate_refine_defects"}:
        if name == "iterate_refine_defects":
            from .seg_workers.tools import Revision
            args["revisions"] = [Revision.model_validate(row) for row in args["revisions"]]
        return function(vol, **args), False, name + str(len(vol.segmentation.stages))
    return vol.cached(name, args, lambda: function(vol, **args))


def images_in(result):
    for record in image_records(result):
        yield record["image_base64"]


def image_records(result):
    if isinstance(result, dict):
        if "image_base64" in result:
            yield result
        for key, value in result.items():
            if key != "image_base64":
                yield from image_records(value)
    elif isinstance(result, list):
        for item in result:
            yield from image_records(item)


def without_images(result):
    if isinstance(result, dict):
        return {key: without_images(value) for key, value in result.items() if key != "image_base64"}
    if isinstance(result, list):
        return [without_images(value) for value in result]
    return result
