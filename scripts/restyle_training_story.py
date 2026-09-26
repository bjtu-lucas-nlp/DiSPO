#!/usr/bin/env python3
"""Restyle archived, audited story manifests without rerunning any evaluation.

CPU only: matplotlib and numpy. No training module is imported or modified.
Input: figures/{problem,motivation,logs}/figure_source_manifest.json.
The source manifests, estimates, intervals, and all checkpoint values are kept.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dehall-story-compact-mpl"))

from paper_figures.compact_story import render_all, CAPTIONS, PALETTE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, required=True, help="Existing figures directory")
    parser.add_argument("--output_dir", type=Path, required=True, help="New, empty destination")
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()
    source, out = args.source_dir.expanduser().resolve(), args.output_dir.expanduser().resolve()
    if source == out or source in out.parents and out.name in {"problem", "motivation", "logs"}:
        parser.error("Do not overwrite an existing source figure directory")
    if out.exists() and any(out.iterdir()):
        parser.error("Output must be empty; existing results are never overwritten")
    if args.dpi < 100:
        parser.error("Use at least 100 dpi")
    data, sources = {}, []
    for kind in ("problem", "motivation", "logs"):
        path = source / kind / "figure_source_manifest.json"
        raw = path.read_bytes()
        data[kind] = json.loads(raw)
        if data[kind].get("pending"):
            parser.error(f"{kind} has pending evidence; finish or audit it before restyling")
        sources.append({"kind": kind, "path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
    out.mkdir(parents=True, exist_ok=True)
    outputs, layout_checks = render_all(data, out, args.dpi)
    for name, caption in CAPTIONS.items():
        (out / (name + "_caption.tex")).write_text(caption + "\n", encoding="utf-8")
    report = {
        "completed": True,
        "operation": "presentation_only_replot_of_archived_audited_manifest",
        "sources": sources,
        "palette": PALETTE,
        "original_estimates_preserved": True,
        "smoothing": "none; lines connect measured values only",
        "uncertainty": "archived pointwise 95% user-cluster intervals; no seed uncertainty",
        "scope": "observed_union diagnostic catalog",
        "changes": ["compact paper layout", "supplied palette", "pointwise CI ribbons on trajectories",
                    "matched-stage ranking made explicit", "unequal-batch lambda sweep separated",
                    "unconnected raw training points; validation kept distinct"],
        "layout_checks": layout_checks,
        "output_files": outputs,
        "renderer_sha256": hashlib.sha256((PROJECT / "paper_figures/compact_story.py").read_bytes()).hexdigest(),
        "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    # Detect unexpected input replacement even though this renderer never writes inputs.
    for record in sources:
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
    (out / "render_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(
        "# Paper training story: compact figures\n\n"
        "原图与原始结果未修改。PDF适合论文排版，SVG保留可编辑文字，PNG用于预览。\n\n"
        "- research_problem_training：偏好margin、排序、slate mass和自由生成违规率的真实checkpoint轨迹。\n"
        "- method_motivation_training：相同batch16的模块组合，依次比较mass loss、违规率和排序；不是训练轨迹。\n"
        "- lambda_rank_sensitivity：单独的batch32权重扫描；0.03仅为validation选择，不代表显著最优。\n"
        "- training_log_diagnostics：原始逐步训练散点与单独的validation实测点，无平滑、补点或合并。\n\n"
        "长说明移入各自caption.tex。所有区间为单seed的user-cluster bootstrap；"
        "observed-union目录不是独立权威目录，slate mass不是catalog mass。"
        "本次仅重绘归档manifest，不重新计算训练或评价指标。\n\n"
        "## 服务器复现\n\n"
        "需要 matplotlib、numpy；在 dehallucination_sdpo_iclr 工程目录执行，"
        "输出目录必须为空或尚不存在：\n\n"
        "```bash\n"
        "python3 scripts/restyle_training_story.py \\\n"
        "  --source_dir ../../evaluation_result/DeHall_LegacyNoise1/PaperTrainingStory/mistral_movielens/seed1958/figures \\\n"
        "  --output_dir ../../evaluation_result/DeHall_LegacyNoise1/PaperTrainingStory/mistral_movielens/seed1958/figures_compact_new\n"
        "```\n\n"
        "当前图注对应 MovieLens / seed1958 数据；其他数据集需先核对相同统计协议并更新图注。\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(out), "completed": True, "figures": len(outputs)//3}, indent=2))


if __name__ == "__main__":
    main()
