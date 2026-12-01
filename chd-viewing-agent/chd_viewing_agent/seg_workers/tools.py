# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 会话分割工具与既有证据编号绑定
from typing import Annotated, Literal

from pydantic import Field

from ..contracts import Contract


class Revision(Contract):
    structure: str
    slice_idx: int = Field(ge=0)
    action: Literal["adjust_box", "add_points", "propagate_from_neighbors", "refine_text_prompt"]
    delta_mm: float = Field(default=0., ge=-50, le=50)
    box_xyxy: tuple[float, float, float, float] | None = None
    pos_points: tuple[tuple[float, float], ...] = ()
    neg_points: tuple[tuple[float, float], ...] = ()
    text: str | None = None
    source: Literal["same_case_neighbor_prediction"] | None = None


def segment_with_voxtell(vol, structures: list[str], pad_mm: Annotated[float, Field(ge=0, le=100)] = 10.):
    return vol.segmentation.coarse(structures, pad_mm)


def refine_with_medsam3(vol, structures: list[str], box_evidence_id: str):
    if box_evidence_id not in vol.segmentation.box_evidence_ids:
        raise ValueError("扩展框证据编号不属于本会话的VoxTell结果")
    return vol.segmentation.refine(structures)


def iterate_refine_defects(vol, revisions: list[Revision]):
    values = []
    from .iterative_refiner import neighbor_prior
    for row in revisions:
        value = row.model_dump(mode="json", exclude_none=True)
        if row.structure not in vol.segmentation.names:
            raise ValueError("精修结构超出数据集配置")
        if row.action == "propagate_from_neighbors":
            prior = neighbor_prior(vol.segmentation.labels, vol.segmentation.names.index(row.structure)+1, row.slice_idx)
            if prior is None:
                raise ValueError("当前缺陷层缺少可用的邻层预测交集")
            value.update(prior)
        values.append(value)
    return vol.segmentation.iterate(values)


TOOLS = {"segment_with_voxtell": (segment_with_voxtell, "仅基于原始CT运行冻结VoxTell，按数据集类别生成prediction及毫米扩框"),
    "refine_with_medsam3": (refine_with_medsam3, "读取本会话粗分割证据，串行执行MedSAM3文本和框提示并融合预测"),
    "iterate_refine_defects": (iterate_refine_defects, "仅批量重算指定缺陷层；真实提示、邻层记忆及无监督无退化代理门控")}
