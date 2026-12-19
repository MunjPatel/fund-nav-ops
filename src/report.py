"""Excel reporting pack for management review (openpyxl formatting, live check formulas)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", fgColor="1F3A5F")
HEADER_FONT = Font(color="FFFFFF", bold=True)
FLAG_FILL = PatternFill("solid", fgColor="FDE2E1")


def _format(ws, pct_cols=(), money_cols=(), bps_cols=()):
    for cell in ws[1]:
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
    for idx, col in enumerate(ws.iter_cols(min_row=1, max_row=1), start=1):
        name = str(col[0].value)
        letter = get_column_letter(idx)
        ws.column_dimensions[letter].width = max(12, min(28, len(name) + 4))
        fmt = None
        if name in pct_cols:
            fmt = "0.00%"
        elif name in money_cols:
            fmt = "#,##0.00"
        elif name in bps_cols:
            fmt = "0.00"
        if fmt:
            for c in ws[letter][1:]:
                c.number_format = fmt
    ws.freeze_panes = "B2"


def write_pack(path: Path, *, summary: pd.DataFrame, trade_breaks: pd.DataFrame, position_breaks: pd.DataFrame,
               cash: pd.DataFrame, nav_check: pd.DataFrame, nav: pd.DataFrame, monthly: pd.DataFrame,
               stats: pd.DataFrame, sleeves: pd.DataFrame) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        trade_breaks.to_excel(xw, sheet_name="Trade_Breaks", index=False)
        position_breaks.to_excel(xw, sheet_name="Position_Breaks", index=False)
        cash.reset_index().rename(columns={"index": "date"}).to_excel(xw, sheet_name="Cash_Recon", index=False)

        nc = nav_check[["internal_navps", "admin_navps"]].reset_index().rename(columns={"index": "date"})
        nc.to_excel(xw, sheet_name="NAV_Verification", index=False)
        nav.reset_index().to_excel(xw, sheet_name="NAV_Daily", index=False)
        monthly.reset_index().to_excel(xw, sheet_name="Monthly_Returns", index=False)
        stats.to_excel(xw, sheet_name="Risk_Stats", index=False)
        sleeves.reset_index().rename(columns={"index": "month"}).to_excel(xw, sheet_name="Sleeve_Attribution", index=False)

        wb = xw.book
        # Live formulas so reviewers can audit the tolerance check in Excel.
        ws = wb["NAV_Verification"]
        ws["D1"], ws["E1"] = "diff_bps", "flag_gt_0.5bp"
        for r in range(2, ws.max_row + 1):
            ws[f"D{r}"] = f"=(C{r}/B{r}-1)*10000"
            ws[f"E{r}"] = f'=IF(ABS(D{r})>0.5,"BREAK","OK")'
        _format(ws, money_cols=("internal_navps", "admin_navps"), bps_cols=("diff_bps",))

        _format(wb["Summary"])
        _format(wb["Trade_Breaks"])
        _format(wb["Position_Breaks"])
        _format(wb["Cash_Recon"], money_cols=("internal", "prime_broker", "diff"))
        _format(wb["NAV_Daily"], money_cols=tuple(nav.columns))
        _format(wb["Monthly_Returns"], pct_cols=tuple(monthly.columns))
        _format(wb["Risk_Stats"])
        _format(wb["Sleeve_Attribution"], pct_cols=tuple(sleeves.columns))
        for row in wb["Cash_Recon"].iter_rows(min_row=2):
            if row[-1].value is True:
                for c in row:
                    c.fill = FLAG_FILL
