"""
將 eBird 政大熱點 (L4285691, 2022-2026) 原始柱狀圖文字檔轉換為 RAG 知識庫：
1. 將每月 4 週資料依清單數 (Sample Size) 加權合併為 1~12 月頻率
2. 移除非物種項目（科、屬、類、斜線混合群）
3. 過濾頻率低於 5% 的稀有紀錄
4. 產出 nccu_birds_by_month.md 與 nccu_birds_by_species.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

NON_SPECIES_KEYWORDS = ("科", "屬", "類", "/")
MIN_FREQ_PCT = 5
TOP_N_PER_MONTH = 15


def is_non_species(taxon_name: str) -> bool:
    """判斷是否為科、屬、類群或雙物種斜線項目。"""
    return any(kw in taxon_name for kw in NON_SPECIES_KEYWORDS)


def parse_ebird_barchart(
    txt_path: Path,
) -> Tuple[List[int], Dict[str, List[float]]]:
    """解析 eBird barchart 文字檔，回傳 48 週樣本數與各物種 48 週頻率。"""
    lines = txt_path.read_text(encoding="utf-8").splitlines()

    sample_sizes: List[int] = []
    species_freqs: Dict[str, List[float]] = {}

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        parts = line.split("\t")
        label = parts[0].strip()

        if label.startswith("Sample Size:"):
            sample_sizes = [int(float(x)) for x in parts[1:49] if x.strip()]
            continue

        if (
            not label
            or label.startswith("Frequency of observations")
            or label.startswith("Number of taxa:")
            or label.startswith("Jan")
        ):
            continue

        if len(parts) >= 49 and not is_non_species(label):
            freqs = [float(x) for x in parts[1:49]]
            species_freqs[label] = freqs

    if len(sample_sizes) != 48:
        raise ValueError(f"預期 48 週樣本數，實際讀到 {len(sample_sizes)} 週")

    return sample_sizes, species_freqs


def compute_monthly_stats(
    sample_sizes: List[int],
    species_freqs: Dict[str, List[float]],
) -> Tuple[Dict[int, int], Dict[str, Dict[int, int]]]:
    """依每週清單數加權計算 1~12 月清單數與各鳥種月頻率（整數百分比）。"""
    monthly_checklists: Dict[int, int] = {}
    species_monthly_pct: Dict[str, Dict[int, int]] = {sp: {} for sp in species_freqs}

    for month in range(1, 13):
        start_idx = (month - 1) * 4
        end_idx = month * 4
        total_lists = sum(sample_sizes[start_idx:end_idx])
        monthly_checklists[month] = total_lists

        for sp, freqs in species_freqs.items():
            if total_lists == 0:
                species_monthly_pct[sp][month] = 0
                continue
            weighted_sum = sum(
                freqs[i] * sample_sizes[i] for i in range(start_idx, end_idx)
            )
            ratio = weighted_sum / total_lists
            species_monthly_pct[sp][month] = round(ratio * 100) if ratio >= 0.05 else 0

    return monthly_checklists, species_monthly_pct


def format_month_markdown(
    monthly_checklists: Dict[int, int],
    species_monthly_pct: Dict[str, Dict[int, int]],
) -> str:
    """產生 nccu_birds_by_month.md 內容。"""
    lines = ["# 政大賞鳥月份資料（eBird 2022-2026，地點 L4285691）", ""]

    for month in range(1, 13):
        checklists = monthly_checklists[month]
        note = "資料量極少，結果不可靠" if checklists < 10 else "資料量充足"

        month_birds = [
            (sp, pct_map[month])
            for sp, pct_map in species_monthly_pct.items()
            if pct_map[month] >= MIN_FREQ_PCT
        ]
        # 依頻率由高到低排序，保留相同頻率的穩定順序
        month_birds.sort(key=lambda item: -item[1])

        lines.append(f"## {month}月")
        lines.append(f"月份：{month}月")
        lines.append(f"清單數：{checklists}（{note}）")
        lines.append("當月常見鳥種（依出現頻率高到低，頻率=該月有多少比例的清單記錄到）：")
        for rank, (sp, pct) in enumerate(month_birds[:TOP_N_PER_MONTH], start=1):
            lines.append(f"{rank}. {sp}：{pct}%")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_species_markdown(
    species_monthly_pct: Dict[str, Dict[int, int]],
) -> str:
    """產生 nccu_birds_by_species.md 內容（僅保留至少一個月 >= 5% 的物種）。"""
    lines = ["# 政大各鳥種最佳觀察月份", ""]

    valid_species = sorted(
        sp
        for sp, pct_map in species_monthly_pct.items()
        if any(pct >= MIN_FREQ_PCT for pct in pct_map.values())
    )

    for sp in valid_species:
        pct_map = species_monthly_pct[sp]
        nonzero_months = sorted(
            ((m, pct) for m, pct in pct_map.items() if pct >= MIN_FREQ_PCT),
            key=lambda item: (-item[1], item[0]),
        )
        best_str = "、".join(f"{m}月({pct}%)" for m, pct in nonzero_months[:3])
        all_months_str = " ".join(f"{m}月{pct_map[m]}%" for m in range(1, 13))

        lines.append(f"## {sp}")
        lines.append(f"鳥種：{sp}")
        lines.append(f"最容易看到的月份：{best_str}")
        lines.append(f"各月頻率：{all_months_str}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_knowledge_base(
    barchart_path: Path,
    month_md_path: Path,
    species_md_path: Path,
    write_files: bool = True,
) -> Tuple[str, str]:
    """執行完整資料處理流程並輸出兩個 Markdown 知識庫檔案。"""
    sample_sizes, species_freqs = parse_ebird_barchart(barchart_path)
    monthly_checklists, species_monthly_pct = compute_monthly_stats(
        sample_sizes, species_freqs
    )

    month_md = format_month_markdown(monthly_checklists, species_monthly_pct)
    species_md = format_species_markdown(species_monthly_pct)

    if write_files:
        month_md_path.write_text(month_md, encoding="utf-8")
        species_md_path.write_text(species_md, encoding="utf-8")

    return month_md, species_md


def main() -> None:
    parser = argparse.ArgumentParser(
        description="從 eBird 原始柱狀圖資料重建政大賞鳥 RAG 知識庫 Markdown"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("ebird_L4285691__2022_2026_1_12_barchart.txt"),
    )
    parser.add_argument(
        "--month-out",
        type=Path,
        default=Path("nccu_birds_by_month.md"),
    )
    parser.add_argument(
        "--species-out",
        type=Path,
        default=Path("nccu_birds_by_species.md"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只計算與檢查統計結果，不覆寫現有 Markdown 檔案",
    )
    args = parser.parse_args()

    month_md, species_md = build_knowledge_base(
        args.input,
        args.month_out,
        args.species_out,
        write_files=not args.dry_run,
    )
    species_count = species_md.count("\n## ")
    print(f"處理完成：共 12 個月份、{species_count} 種達 5% 門檻的鳥種。")
    if args.dry_run:
        print("（dry-run 模式，未覆寫現有檔案）")


if __name__ == "__main__":
    main()
