#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
soc_generate.py
SoC 工程描述文件管理脚本。

支持的命令：
    init    初始化工程文件 (必填 --top, 可选 --sub)
    add     向工程追加子模块 (--sub 必填，去重)
    update  更新工程的 top 或 subs (--top / --sub 至少一个)
    delete  从工程中删除指定子模块 (--sub 必填)

工程文件结构 (默认与 --top 同路径同名、扩展名换为 .json；可用 -o 覆盖)：
    {
        "top":  "top.v",
        "prefix": "u",
        "subs": [
            {"file": "sub_module_0.v", "count": 1},
            {"file": "sub_module_2.v", "count": 3}
        ]
    }

--sub 语法：
    name.v        例化 1 次（默认）
    name.v=N      例化 N 次（N 为正整数）

--prefix 语义（仅 init 可用）：
    作为 Verilog 例化实例名前缀存入工程文件；默认 'u'。
    单例化 → '<prefix>_<sub_module>'
    多例化 → '<prefix>_<sub_module>_<index>'（index 从 0 开始）

双轨输出：
    1. <output>     —— 工程描述文件；默认为 --top 同路径同名但后缀为 .json，
                       例如 --top rtl/cpu.v → rtl/cpu.json；可用 -o/--output 显式覆盖。
    2. <top>.v       —— 顶层 Verilog 文件，根据工程描述自动生成；
                       init/add/update/delete 每次执行都会覆盖。
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type


# ============== 日志 ==============
def setup_logger(verbose: bool = False) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return logging.getLogger("soc_generate")


# ============== 数据模型 ==============
@dataclass
class Context:
    """贯穿整个管道的上下文。"""
    command: str
    output_path: Path
    options: Dict[str, Any]


# ============== 工程文件读写工具 ==============
def load_project(path: Path) -> Dict[str, Any]:
    """加载已有工程文件，不存在则返回空骨架。"""
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"工程文件 {path} 不是合法 JSON: {e}")
    return {"top": None, "prefix": "u", "subs": []}


def save_project(path: Path, proj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(proj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ============== --sub 语法解析 ==============
# 形如 "sub_module_2.v=3" → {"file": "sub_module_2.v", "count": 3}
# 形如 "sub_module_0.v"   → {"file": "sub_module_0.v", "count": 1}
_SUB_PATTERN = re.compile(r"^\s*(.+?\.v)\s*(?:=\s*(\d+))?\s*$")


def parse_sub_token(token: str) -> Dict[str, Any]:
    m = _SUB_PATTERN.match(token)
    if not m:
        raise ValueError(
            f"非法的 --sub 项: {token!r}, 期望 'name.v' 或 'name.v=N'"
        )
    name, count_str = m.group(1), m.group(2)
    count = int(count_str) if count_str else 1
    if count <= 0:
        raise ValueError(f"例化次数必须 > 0: {token!r}")
    return {"file": name, "count": count}


def parse_sub_tokens(tokens: List[str]) -> List[Dict[str, Any]]:
    return [parse_sub_token(t) for t in tokens]


# ============== 子模块文件存在性校验 ==============
def validate_sub_files_exist(subs: List[Dict[str, Any]]) -> None:
    """校验 subs 列表中所有 file 字段对应的 .v 文件是否存在于磁盘。"""
    missing: List[str] = [s["file"] for s in subs if not Path(s["file"]).exists()]
    if missing:
        raise FileNotFoundError(f"以下子模块文件不存在: {missing}")


# ============== Verilog 轻量解析器（仅正则，不依赖 pyverilog）==============
_COMMENT_LINE_RE = re.compile(r"//[^\n]*")
_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


def _strip_verilog_comments(text: str) -> str:
    text = _COMMENT_BLOCK_RE.sub("", text)
    text = _COMMENT_LINE_RE.sub("", text)
    return text


def _split_top_level_commas(s: str) -> List[str]:
    """按顶层（括号深度 0）逗号切分。"""
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_balanced_parens(text: str, start: int) -> Tuple[str, int]:
    """text[start] 必须是 '('，返回 (内层文本, 闭括号之后的索引)。"""
    if start >= len(text) or text[start] != "(":
        raise ValueError("期望 '(' 但未找到")
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError("Verilog 模块声明括号不匹配")


_PARAM_TOKEN_RE = re.compile(
    r"^(?:parameter\b)?\s*"
    r"(?:[A-Za-z_]\w*\s+)?"           # 可选类型 (integer/int/string 等)
    r"(?:signed\s+)?"
    r"(?:\[[^\]]*\]\s*)?"             # 可选位宽
    r"([A-Za-z_]\w*)\s*=\s*(.+)$",
    re.DOTALL,
)

_PORT_ANSI_RE = re.compile(
    r"^\s*(input|output|inout)\b\s*"
    r"(?:wire|reg|logic)?\s*"
    r"(?:signed\s+)?"
    r"(\[[^\]]*\])?\s*"
    r"([A-Za-z_]\w*)\s*$"
)

_BARE_NAME_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*$")

_BODY_PORT_DECL_RE = re.compile(
    r"\b(input|output|inout)\b\s*"
    r"(?:wire|reg|logic)?\s*"
    r"(?:signed\s+)?"
    r"(\[[^\]]*\])?\s*"
    r"([\w\s,]+?)\s*;"
)

_BODY_PARAM_DECL_RE = re.compile(
    r"\bparameter\b\s+"
    r"(?:[A-Za-z_]\w*\s+)?"
    r"(?:signed\s+)?"
    r"(?:\[[^\]]*\]\s*)?"
    r"([A-Za-z_]\w*)\s*=\s*([^;,]+)"
)

_WIDTH_RE = re.compile(r"^\s*\[\s*(.+?)\s*:\s*(.+?)\s*\]\s*$")


def _parse_width(width: str) -> Tuple[str, str]:
    """从 '[msb:lsb]' 提取 (msb, lsb)。无位宽返回 ('0','0')，即 1 bit。"""
    if not width:
        return "0", "0"
    m = _WIDTH_RE.match(width)
    if not m:
        return "0", "0"
    return m.group(1), m.group(2)


def parse_verilog_module(path: Path) -> Dict[str, Any]:
    """解析 .v 文件，提取 module 名、parameter 列表、port 列表。

    仅处理文件中的第一个 module；同时支持 ANSI 与非 ANSI 端口风格。
    """
    text = _strip_verilog_comments(path.read_text(encoding="utf-8"))

    m = re.search(r"\bmodule\s+([A-Za-z_]\w*)", text)
    if not m:
        raise ValueError(f"{path}: 未找到 module 声明")
    name = m.group(1)
    pos = m.end()

    while pos < len(text) and text[pos].isspace():
        pos += 1

    parameters: List[Dict[str, str]] = []
    if pos < len(text) and text[pos] == "#":
        pos += 1
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "(":
            raise ValueError(f"{path}: '#' 之后未找到 '('")
        inner, pos = _extract_balanced_parens(text, pos)
        for token in _split_top_level_commas(inner):
            mm = _PARAM_TOKEN_RE.match(token)
            if mm:
                parameters.append({
                    "name": mm.group(1),
                    "default": mm.group(2).strip(),
                })
        while pos < len(text) and text[pos].isspace():
            pos += 1

    ports: List[Dict[str, str]] = []
    if pos < len(text) and text[pos] == "(":
        inner, pos = _extract_balanced_parens(text, pos)
        last_dir, last_width = "", ""
        for token in _split_top_level_commas(inner):
            if not token:
                continue
            mm = _PORT_ANSI_RE.match(token)
            if mm:
                last_dir = mm.group(1)
                last_width = mm.group(2) or ""
                ports.append({
                    "name": mm.group(3),
                    "direction": last_dir,
                    "width": last_width,
                })
                continue
            bm = _BARE_NAME_RE.match(token)
            if bm:
                # ANSI 风格的延续项（沿用上一个方向/位宽），或非 ANSI 风格仅给名字。
                ports.append({
                    "name": bm.group(1),
                    "direction": last_dir,
                    "width": last_width,
                })

    # 扫 module body：
    #   1. 宽容策略——body 中出现的 input/output/inout 都当端口
    #      （能回填的回填原有占位项，未出现在括号里的直接追加）；
    #   2. body 中的 parameter 与 #(...) 去重后合并。
    end_m = re.search(r"\bendmodule\b", text[pos:])
    body = text[pos:pos + end_m.start()] if end_m else text[pos:]

    existing = {p["name"]: p for p in ports}
    for dm in _BODY_PORT_DECL_RE.finditer(body):
        direction = dm.group(1)
        width = dm.group(2) or ""
        for nm in [n.strip() for n in dm.group(3).split(",") if n.strip()]:
            if nm in existing:
                p = existing[nm]
                if not p["direction"]:
                    p["direction"] = direction
                    p["width"] = width
            else:
                new_port = {"name": nm, "direction": direction, "width": width}
                ports.append(new_port)
                existing[nm] = new_port

    seen = {p["name"] for p in parameters}
    for pm in _BODY_PARAM_DECL_RE.finditer(body):
        nm = pm.group(1)
        if nm not in seen:
            parameters.append({"name": nm, "default": pm.group(2).strip()})
            seen.add(nm)

    # 为每个 port 解析出 msb / lsb（保留原始 width 字符串）
    for p in ports:
        msb, lsb = _parse_width(p.get("width", ""))
        p["msb"] = msb
        p["lsb"] = lsb

    return {"name": name, "parameters": parameters, "ports": ports}


def _ensure_sub_info(item: Dict[str, Any]) -> Dict[str, Any]:
    """渲染时按需补齐 sub 的 module/parameters/ports（fallback：从磁盘解析）。"""
    if "parameters" in item and "ports" in item and "module" in item:
        return item
    info = parse_verilog_module(Path(item["file"]))
    return {
        **item,
        "module": info["name"],
        "parameters": info["parameters"],
        "ports": info["ports"],
    }


# ============== top.v 渲染器 ==============
def render_top_v(top_path: Path, prefix: str,
                 subs: List[Dict[str, Any]]) -> str:
    """根据工程描述渲染 top.v 文本。

    - 顶层端口列表保持空（用户后续手填）；
    - 子模块按解析得到的 parameter / port 例化；
    - 端口全部悬空（'.port()'），不在顶层暴露未连端口；
    - 实例名规则：
        单例化 → '<prefix>_<sub_module>'
        多例化 → '<prefix>_<sub_module>_<index>'（index 从 0 开始）
    """
    module_name = top_path.stem
    lines: List[str] = [
        "// Auto-generated by soc_generate.py — DO NOT EDIT (manual edits will be overwritten)",
        f"module {module_name} (",
        "    // TODO: 顶层端口",
        ");",
        "",
    ]
    for item in subs:
        info = _ensure_sub_info(item)
        sub_module: str = info.get("module") or Path(item["file"]).stem
        count: int = item["count"]
        parameters: List[Dict[str, str]] = info.get("parameters", [])
        ports: List[Dict[str, str]] = info.get("ports", [])
        if count == 1:
            inst_names = [f"{prefix}_{sub_module}"]
        else:
            inst_names = [f"{prefix}_{sub_module}_{i}" for i in range(count)]
        for inst in inst_names:
            lines.extend(_render_instance(sub_module, inst, parameters, ports))
            lines.append("")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def _render_instance(module: str, inst: str,
                     parameters: List[Dict[str, str]],
                     ports: List[Dict[str, str]]) -> List[str]:
    out: List[str] = []
    if parameters:
        out.append(f"    {module} #(")
        for i, p in enumerate(parameters):
            sep = "," if i < len(parameters) - 1 else ""
            out.append(f"        .{p['name']}({p['default']}){sep}")
        out.append(f"    ) {inst} (")
    else:
        out.append(f"    {module} {inst} (")
    if ports:
        for i, port in enumerate(ports):
            sep = "," if i < len(ports) - 1 else ""
            out.append(f"        .{port['name']}(){sep}")
    else:
        out.append("        // 无端口")
    out.append("    );")
    return out


# ============== Processor（策略模式 + 注册表）==============
class ProcessorBase(ABC):
    name: str = ""

    @abstractmethod
    def process(self, ctx: Context) -> Dict[str, Any]: ...


_PROCESSORS: Dict[str, Type[ProcessorBase]] = {}


def register_processor(cls: Type[ProcessorBase]) -> Type[ProcessorBase]:
    _PROCESSORS[cls.name] = cls
    return cls


def get_processor(name: str) -> ProcessorBase:
    if name not in _PROCESSORS:
        raise ValueError(f"未知命令: {name}, 可选: {sorted(_PROCESSORS)}")
    return _PROCESSORS[name]()


# ---------- init ----------
@register_processor
class InitProcessor(ProcessorBase):
    """init: 初始化工程文件。"""
    name = "init"

    def process(self, ctx: Context) -> Dict[str, Any]:
        log = logging.getLogger("soc_generate")
        top: str = ctx.options["top"]
        subs = parse_sub_tokens(ctx.options.get("sub", []))
        prefix_opt: Optional[str] = ctx.options.get("prefix")
        prefix: str = "u" if prefix_opt is None else prefix_opt
        log.info(
            "init 解析参数: top=%s, prefix=%s, subs=%s", top, prefix, subs
        )

        validate_sub_files_exist(subs)

        # 解析每个 sub.v，把 module 名 / parameter / port 信息嵌入工程文件
        enriched: List[Dict[str, Any]] = []
        for sub in subs:
            info = parse_verilog_module(Path(sub["file"]))
            log.debug(
                "解析 %s: module=%s, parameters=%s, ports=%s",
                sub["file"], info["name"], info["parameters"], info["ports"],
            )
            enriched.append({
                "file": sub["file"],
                "count": sub["count"],
                "module": info["name"],
                "parameters": info["parameters"],
                "ports": info["ports"],
            })

        return {
            "top": top,
            "prefix": prefix,
            "subs": enriched,
        }


# ---------- add ----------
@register_processor
class AddProcessor(ProcessorBase):
    """add: 向工程追加子模块（去重，保持顺序）。"""
    name = "add"

    def process(self, ctx: Context) -> Dict[str, Any]:
        top: str = ctx.options["top"]
        new_items = parse_sub_tokens(ctx.options.get("sub", []))
        if not new_items:
            raise ValueError("add 必须指定 --sub <子模块.v ...>")
        if not ctx.output_path.exists():
            raise FileNotFoundError(
                f"工程文件不存在: {ctx.output_path}（请先 init）"
            )

        validate_sub_files_exist(new_items)

        proj = load_project(ctx.output_path)
        if proj.get("top") != top:
            raise ValueError(
                f"--top 与工程现有 top 不一致: 工程={proj.get('top')!r}, 传入={top!r}"
            )

        proj.setdefault("subs", [])
        index = {it["file"]: it for it in proj["subs"]}
        for item in new_items:
            if item["file"] in index:
                index[item["file"]]["count"] += item["count"]
            else:
                proj["subs"].append(item)
                index[item["file"]] = item
        return proj


# ---------- update ----------
@register_processor
class UpdateProcessor(ProcessorBase):
    """update: 更新工程的 top 和/或 subs（subs 为整体替换）。"""
    name = "update"

    def process(self, ctx: Context) -> Dict[str, Any]:
        top: str = ctx.options["top"]
        new_items = parse_sub_tokens(ctx.options.get("sub", []))
        if not ctx.output_path.exists():
            raise FileNotFoundError(
                f"工程文件不存在: {ctx.output_path}（请先 init）"
            )
        if new_items:
            validate_sub_files_exist(new_items)

        proj = load_project(ctx.output_path)
        proj["top"] = top
        if new_items:
            proj["subs"] = new_items
        return proj


# ---------- delete ----------
@register_processor
class DeleteProcessor(ProcessorBase):
    """delete: 从工程中删除指定子模块。"""
    name = "delete"

    def process(self, ctx: Context) -> Dict[str, Any]:
        top: str = ctx.options["top"]
        raw_targets = ctx.options.get("sub", [])
        if not raw_targets:
            raise ValueError("delete 必须指定 --sub <子模块.v ...>")
        target_set = {parse_sub_token(t)["file"] for t in raw_targets}
        if not ctx.output_path.exists():
            raise FileNotFoundError(
                f"工程文件不存在: {ctx.output_path}（请先 init）"
            )

        proj = load_project(ctx.output_path)
        if proj.get("top") != top:
            raise ValueError(
                f"--top 与工程现有 top 不一致: 工程={proj.get('top')!r}, 传入={top!r}"
            )

        before = len(proj.get("subs", []))
        proj["subs"] = [
            it for it in proj.get("subs", []) if it["file"] not in target_set
        ]
        removed = before - len(proj["subs"])
        if removed == 0:
            raise ValueError(f"未找到任何要删除的子模块: {sorted(target_set)}")
        return proj


# ============== Controller ==============
class Controller:
    def __init__(self, logger: logging.Logger):
        self.log = logger

    def run(self, ctx: Context) -> None:
        self.log.info("命令=%s, 工程文件=%s, options=%s",
                      ctx.command, ctx.output_path, ctx.options)
        processor = get_processor(ctx.command)
        result = processor.process(ctx)
        save_project(ctx.output_path, result)
        self.log.info("写入工程文件 -> %s", ctx.output_path)
        self._regenerate_top(result)

    def _regenerate_top(self, proj: Dict[str, Any]) -> None:
        top_path = Path(proj["top"])
        prefix: str = proj.get("prefix", "u")
        subs: List[Dict[str, Any]] = proj.get("subs", [])
        content = render_top_v(top_path, prefix, subs)
        top_path.parent.mkdir(parents=True, exist_ok=True)
        top_path.write_text(content, encoding="utf-8")
        self.log.info("生成顶层文件 -> %s", top_path)


# ============== CLI ==============
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="soc_generate",
        description="SoC 工程描述文件管理：init / add / update / delete",
    )
    p.add_argument("command",
                   choices=sorted(_PROCESSORS.keys()),
                   help="要执行的命令")
    p.add_argument("-o", "--output", default=None,
                   help="工程描述文件路径 (JSON)，可含目录；默认为 --top 同路径同名但扩展名换为 .json")
    p.add_argument("--top", required=True,
                   help="顶层模块文件 (.v)。init/update 必填；add/delete 可传但不使用")
    p.add_argument("--sub", nargs="+", default=[],
                   help="子模块文件列表 (.v)，可一次传多个；用 'name.v=N' 指定例化 N 次")
    p.add_argument("--prefix", default=None,
                   help="Verilog 例化实例名前缀（仅 init 可用）；默认 'u'，例化名为 '<prefix>_<sub>'")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="开启调试日志")
    return p


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    log = setup_logger(args.verbose)
    try:
        if args.command != "init" and args.prefix is not None:
            raise ValueError(
                f"--prefix 仅 init 命令可用，当前命令为 {args.command!r}"
            )
        output_path = (
            Path(args.output) if args.output is not None
            else Path(args.top).with_suffix(".json")
        )
        ctx = Context(
            command=args.command,
            output_path=output_path,
            options={
                "top": args.top,
                "sub": list(args.sub),
                "prefix": args.prefix,
            },
        )
        Controller(log).run(ctx)
        return 0
    except Exception as e:  # 顶层兜底
        log.error("执行失败: %s", e, exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())
