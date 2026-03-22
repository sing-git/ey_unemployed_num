import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 0. Configuration
REFERENCE_DATE = pd.Timestamp('2024-06-01')
LOOKBACK_DAYS = 28  # ILO: previous 4 weeks

EM_CANTONS = ['Bern / Berne', 'Fribourg / Freiburg', 'Solothurn', 'Neuchâtel', 'Jura']


df = pd.read_csv('hy Hackaton_edited  - NEW Summary - Overall.csv')
print(f"Raw data: {len(df):,} rows\n")

# 2. Data quality checks
issues = {}

# (A) Canton: foreign countries and invalid values
VALID_SWISS_CANTONS = [
    'Aargau', 'Appenzell Ausserrhoden', 'Appenzell Innerrhoden',
    'Basel-Landschaft', 'Basel-Stadt', 'Bern / Berne', 'Fribourg / Freiburg',
    'Genève', 'Glarus', 'Graubünden / Grigioni', 'Graubünden / Grigioni / Grischun',
    'Jura', 'Luzern', 'Neuchâtel', 'Nidwalden', 'Obwalden', 'Schaffhausen',
    'Schwyz', 'Solothurn', 'St. Gallen', 'Thurgau', 'Ticino', 'Uri',
    'Valais / Wallis', 'Vaud', 'Zug', 'Zürich'
]
invalid_canton_mask = ~df['canton'].isin(VALID_SWISS_CANTONS)
issues['invalid_canton'] = invalid_canton_mask.sum()

# (B) Birthdate parse failures and age anomalies
df['birthdate_parsed'] = pd.to_datetime(df['birthdate'], format='%d.%m.%Y', errors='coerce')
df['age'] = (REFERENCE_DATE - df['birthdate_parsed']).dt.days / 365 #365.25
invalid_age_mask = df['age'].isna() | (df['age'] < 0) | (df['age'] > 150)
issues['invalid_age'] = invalid_age_mask.sum()

# (C) job_looking_end anomalies:
#     '10010-12-31' is an invalid date value → filter out
sentinel_mask = df['job_looking_end'] == '10010-12-31'
issues['invalid_job_end_sentinel'] = sentinel_mask.sum()

df['job_start'] = pd.to_datetime(df['job_looking_start'], errors='coerce')
df['job_end'] = pd.to_datetime(df['job_looking_end'], errors='coerce')

print("=== Data Quality Issues ===")
print(f"  Invalid canton (foreign countries included): {issues['invalid_canton']:,}")
print(f"  Invalid age (parse failure / negative / >120): {issues['invalid_age']:,}")
print(f"  job_looking_end = '10010-12-31' (invalid date, NaT after coerce → excluded from ILO only): {issues['invalid_job_end_sentinel']:,}")
print(f"  has_job=0 && available_for_job=NaN (5 records): availability unknown, included in population but excluded from ILO count")
print(f"  -> Canton recovery via PLZ will be applied after valid-canton baseline is built\n")

# 3. Filter to valid Swiss cantons
# Sentinel records (job_looking_end='10010-12-31') are kept for population counts;
# their job_end becomes NaT after pd.to_datetime coerce, so cond_looking = False → excluded from ILO automatically
df_clean = df[df['canton'].isin(VALID_SWISS_CANTONS)].copy()

# (D) Canton recovery via PLZ lookup
# Build zipcode → canton mapping from valid records (most frequent canton per zipcode)
df_clean['zipcode_num'] = pd.to_numeric(df_clean['zipcode'], errors='coerce')
plz_to_canton = (
    df_clean.groupby('zipcode_num')['canton']
    .agg(lambda x: x.mode().iloc[0])
    .to_dict()
)

# Recover records with canton="Switzerland" (data entry error) + valid Swiss zipcode (1000–9999)
# Exclude genuine foreign-country labels (Nigeria, Germany, etc.) even if they have Swiss zipcodes
RECOVERABLE_CANTON_LABELS = ['Switzerland']
df_invalid_canton = df[
    df['canton'].isin(RECOVERABLE_CANTON_LABELS)
].copy()
df_invalid_canton['zipcode_num'] = pd.to_numeric(df_invalid_canton['zipcode'], errors='coerce')
ch_zip_mask = df_invalid_canton['zipcode_num'].between(1000, 9999)
df_invalid_canton.loc[ch_zip_mask, 'canton'] = (
    df_invalid_canton.loc[ch_zip_mask, 'zipcode_num'].map(plz_to_canton)
)
df_recovered = df_invalid_canton[df_invalid_canton['canton'].isin(VALID_SWISS_CANTONS)]
print(f"Canton recovery via PLZ: {len(df_recovered):,} records restored")

df_clean = pd.concat([df_clean, df_recovered], ignore_index=True)

# Filter to Espace Mittelland cantons
df_em = df_clean[df_clean['canton'].isin(EM_CANTONS)].copy()

# 4. ILO unemployment classification
# ILO criteria (all must be satisfied):
# [1] Age 15-74
# [2] Not gainfully employed during reference week (has_job = 0)
# [3] Actively looking for work during the previous 4 weeks
#     -> job_start <= REFERENCE_DATE
#        AND job_end >= REFERENCE_DATE - 28 days
# [4] Available for work (available_for_job = 1)

lookback_start = REFERENCE_DATE - pd.Timedelta(days=LOOKBACK_DAYS)

# sentinel records: job_looking_end='10010-12-31' → invalid date
# kept in df_em/df_clean for population counts, but explicitly excluded from ILO criterion [3]
# (pd.to_datetime coerce would turn them to NaT and they'd fail date comparison anyway,
#  but explicit masking makes intent clear)
sentinel_em    = df_em['job_looking_end']    == '10010-12-31'
sentinel_clean = df_clean['job_looking_end'] == '10010-12-31'

cond_age      = (df_em['age'] >= 15) & (df_em['age'] <= 74)
cond_no_job   = df_em['has_job'] == 0
cond_looking  = (df_em['job_start'] <= REFERENCE_DATE) & (df_em['job_end'] >= lookback_start) & ~sentinel_em
cond_avail    = df_em['available_for_job'] == 1

df_em['ilo_unemployed'] = cond_age & cond_no_job & cond_looking & cond_avail

# 5. Labour supply (economically active persons)
# Economically active = employed + ILO unemployed
condition_employed_age = (df_em['age'] >= 15) & (df_em['age'] <= 74)
df_em['is_employed'] = (df_em['has_job'] == 1) & condition_employed_age
df_em['is_economically_active'] = df_em['is_employed'] | df_em['ilo_unemployed']

# 5b. Apply ILO classification to ALL Swiss cantons (for full comparison)
condition_age_all      = (df_clean['age'] >= 15) & (df_clean['age'] <= 74)
condition_no_job_all   = df_clean['has_job'] == 0
condition_looking_all  = (df_clean['job_start'] <= REFERENCE_DATE) & (df_clean['job_end'] >= lookback_start) & ~sentinel_clean
condition_avail_all    = df_clean['available_for_job'] == 1

df_clean['ilo_unemployed']        = condition_age_all & condition_no_job_all & condition_looking_all & condition_avail_all
df_clean['is_employed']           = (df_clean['has_job'] == 1) & condition_employed_age
df_clean['is_economically_active'] = df_clean['is_employed'] | df_clean['ilo_unemployed']

# 6. Final results
df_em_valid_age = df_em[~invalid_age_mask.reindex(df_em.index, fill_value=False)]

population_em       = len(df_em)                              # total EM population
population_em_valid = len(df_em_valid_age)                    # population with valid age data
unemployed_ilo      = df_em['ilo_unemployed'].sum()           # ILO unemployed count
economically_active = df_em['is_economically_active'].sum()   # economically active persons
employed_count      = df_em['is_employed'].sum()              # employed persons

unemployment_rate = (unemployed_ilo / economically_active * 100) if economically_active > 0 else 0

population_ch_total = len(df_clean)

print("=" * 55)
print("  Espace Mittelland Results (reference: 2024-06-01)")
print(f"  Total population (Switzerland):              {population_ch_total:>8,}")
print(f"  Total population (Espace Mittelland):        {population_em:>8,}")
print(f"  Population with valid age data:              {population_em_valid:>8,}")
print(f"  Economically active persons:                 {economically_active:>8,}")
print(f"  Employed persons:                            {employed_count:>8,}")
print(f"  ILO unemployed:                              {unemployed_ilo:>8,}")
print(f"  ILO unemployment rate:                       {unemployment_rate:>8.2f}%")
print("=" * 55)
print()


print("=== Canton Breakdown (Espace Mittelland cantons) ===")
canton_summary = df_em.groupby('canton').agg(
    population=('id', 'count'),
    employed=('is_employed', 'sum'),
    ilo_unemployed=('ilo_unemployed', 'sum'),
    economically_active=('is_economically_active', 'sum')
).reset_index()
canton_summary['unemployment_rate_pct'] = (
    canton_summary['ilo_unemployed'] / canton_summary['economically_active'] * 100
).round(2)
print(canton_summary.to_string(index=False))

# All cantons + Switzerland total
print("\n=== All Swiss Cantons Breakdown ===")
all_canton_summary = df_clean.groupby('canton').agg(
    population=('id', 'count'),
    employed=('is_employed', 'sum'),
    ilo_unemployed=('ilo_unemployed', 'sum'),
    economically_active=('is_economically_active', 'sum')
).reset_index()
all_canton_summary['unemployment_rate_pct'] = (
    all_canton_summary['ilo_unemployed'] / all_canton_summary['economically_active'] * 100
).round(2)

# Switzerland total row
ch_total = pd.DataFrame([{
    'canton': 'SWITZERLAND (Total)',
    'population': all_canton_summary['population'].sum(),
    'employed': all_canton_summary['employed'].sum(),
    'ilo_unemployed': all_canton_summary['ilo_unemployed'].sum(),
    'economically_active': all_canton_summary['economically_active'].sum(),
    'unemployment_rate_pct': round(
        all_canton_summary['ilo_unemployed'].sum() / all_canton_summary['economically_active'].sum() * 100, 2
    ),
}])
all_canton_summary = pd.concat([all_canton_summary.sort_values('canton'), ch_total], ignore_index=True)
print(all_canton_summary.to_string(index=False))

# 7. Filter funnel (transparency)
print("\n=== ILO Filter Funnel (Espace Mittelland cantons) ===")
print(f"  Total Espace Mittelland records:              {len(df_em):>6,}")
print(f"  [excl] Sentinel (invalid job_end):            {sentinel_em.sum():>6,}")
print(f"  [1] Age 15-74:                 {cond_age.sum():>6,}  (excluded: {(~cond_age).sum():,} incl. missing)")
print(f"  [2] Not employed (has_job=0):  {cond_no_job.sum():>6,}")
print(f"  [3] Active search (4 weeks):   {cond_looking.sum():>6,}")
print(f"  [4] Available for work:        {cond_avail.sum():>6,}")
print(f"  -> ILO unemployed (all met):   {df_em['ilo_unemployed'].sum():>6,}")

# ─────────────────────────────────────────────
# 8. Charts for presentation
# ─────────────────────────────────────────────
import math

DARK  = '#2B2B2B'
MID   = '#888888'
LIGHT = '#CCCCCC'

def apply_chart_style(ax):
    ax.set_facecolor('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(LIGHT)
    ax.spines['bottom'].set_color(LIGHT)
    ax.tick_params(colors=DARK)
    ax.yaxis.label.set_color(DARK)
    ax.xaxis.label.set_color(DARK)
    ax.title.set_color(DARK)

# Switzerland overall unemployment rate for comparison
ch_ilo_total    = df_clean['ilo_unemployed'].sum()
ch_active_total = df_clean['is_economically_active'].sum()
ch_rate = ch_ilo_total / ch_active_total * 100 if ch_active_total > 0 else 0

# Chart 1: Key numbers summary cards (good for opening slide)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
fig.patch.set_facecolor('white')
card_data = [
    ('Total Population\n(Espace Mittelland)', f'{population_em:,}', LIGHT),
    ('ILO Unemployed\nPersons', f'{int(unemployed_ilo):,}', MID),
    ('ILO Unemployment\nRate', f'{unemployment_rate:.1f}%', DARK),
]
for ax, (label, value, bg) in zip(axes, card_data):
    ax.set_facecolor(bg)
    txt_col = 'white' if bg == DARK else DARK
    ax.text(0.5, 0.58, value, ha='center', va='center', fontsize=32,
            fontweight='bold', color=txt_col, transform=ax.transAxes)
    ax.text(0.5, 0.2, label, ha='center', va='center', fontsize=9,
            color=txt_col, transform=ax.transAxes, linespacing=1.5)
    ax.axis('off')
fig.suptitle('Espace Mittelland — Labour Market Snapshot  (Reference: June 2024)',
             fontweight='bold', fontsize=11, color=DARK, y=1.02)
plt.tight_layout()
plt.savefig('chart_1_overview.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# Chart 2: Unemployment rate by canton
fig, ax = plt.subplots(figsize=(7, 3.5))
fig.patch.set_facecolor('white')
cs = canton_summary.sort_values('unemployment_rate_pct')
bars = ax.barh(cs['canton'], cs['unemployment_rate_pct'], color=DARK, height=0.5)
for bar, val in zip(bars, cs['unemployment_rate_pct']):
    ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
            f'{val:.1f}%', va='center', fontsize=9, color=DARK)
ax.axvline(unemployment_rate, color=MID, linestyle='--', linewidth=1.2,
           label=f'Espace Mittelland avg: {unemployment_rate:.1f}%')
ax.legend(fontsize=8, frameon=False)
ax.set_xlabel('ILO Unemployment Rate (%)')
ax.set_title('Unemployment Rate by Canton\n(Espace Mittelland)', fontweight='bold', fontsize=10)
apply_chart_style(ax)
plt.tight_layout()
plt.savefig('chart_2_canton_rates.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# Chart 3: Population breakdown donut
fig, ax = plt.subplots(figsize=(6, 5))
fig.patch.set_facecolor('white')
inactive_count = population_em - int(employed_count) - int(unemployed_ilo)
donut_sizes  = [int(employed_count), int(unemployed_ilo), inactive_count]
donut_labels = [
    f'Employed\n{int(employed_count):,}',
    f'ILO Unemployed\n{int(unemployed_ilo):,}',
    f'Inactive / Outside\nAge Range 15-74\n{inactive_count:,}'
]
donut_colors = [LIGHT, DARK, '#E0E0E0']
wedges, texts = ax.pie(donut_sizes, labels=donut_labels, colors=donut_colors,
                       startangle=90, wedgeprops=dict(width=0.5),
                       textprops=dict(color=DARK, fontsize=8.5))
# put percentage text inside each donut ring segment
for i, wedge in enumerate(wedges):
    angle = (wedge.theta1 + wedge.theta2) / 2
    x = 0.72 * math.cos(math.radians(angle))
    y = 0.72 * math.sin(math.radians(angle))
    pct = donut_sizes[i] / sum(donut_sizes) * 100
    txt_col = 'white' if donut_colors[i] == DARK else DARK
    ax.text(x, y, f'{pct:.1f}%', ha='center', va='center',
            fontsize=9, fontweight='bold', color=txt_col)
ax.set_title('Population Breakdown\n(Espace Mittelland, June 2024)',
             fontweight='bold', fontsize=11, color=DARK)
plt.tight_layout()
plt.savefig('chart_3_population_donut.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# Chart 4: ILO filter funnel — explains exactly how we arrive at the unemployment number
fig, ax = plt.subplots(figsize=(8, 4))
fig.patch.set_facecolor('white')
funnel_labels = [
    'Total\nEspace\nMittelland',
    '[1] Age\n15-74',
    '[2] No\nJob',
    '[3] Actively\nSearching',
    '[4] Available\nfor Work',
    'ILO\nUnemployed'
]
funnel_counts = [
    len(df_em),
    int(cond_age.sum()),
    int(cond_no_job.sum()),
    int(cond_looking.sum()),
    int(cond_avail.sum()),
    int(df_em['ilo_unemployed'].sum())
]
bar_colors = [LIGHT, LIGHT, LIGHT, LIGHT, MID, DARK]
bars = ax.bar(range(len(funnel_labels)), funnel_counts, color=bar_colors, width=0.6)
for bar, val in zip(bars, funnel_counts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
            f'{val:,}', ha='center', fontsize=9, color=DARK)
ax.set_xticks(range(len(funnel_labels)))
ax.set_xticklabels(funnel_labels, fontsize=8)
ax.set_ylabel('Number of Persons')
ax.set_title('How We Count ILO Unemployed — Espace Mittelland',
             fontweight='bold', fontsize=10)
apply_chart_style(ax)
plt.tight_layout()
plt.savefig('chart_4_ilo_funnel.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# Chart 5: Espace Mittelland vs Switzerland comparison
fig, ax = plt.subplots(figsize=(5, 3.5))
fig.patch.set_facecolor('white')
comp_labels = ['Espace\nMittelland', 'Switzerland\n(All Cantons)']
comp_rates  = [unemployment_rate, ch_rate]
comp_colors = [DARK, LIGHT]
bars = ax.bar(comp_labels, comp_rates, color=comp_colors, width=0.4)
for bar, val in zip(bars, comp_rates):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.1,
            f'{val:.1f}%', ha='center', fontsize=13, fontweight='bold', color=DARK)
ax.set_ylabel('ILO Unemployment Rate (%)')
ax.set_ylim(0, max(comp_rates) * 1.35)
ax.set_title('Espace Mittelland vs Switzerland\nILO Unemployment Rate (June 2024)',
             fontweight='bold', fontsize=10)
apply_chart_style(ax)
plt.tight_layout()
plt.savefig('chart_5_em_vs_ch.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

print("-> Charts saved: chart_1_overview.png  chart_2_canton_rates.png  chart_3_population_donut.png  chart_4_ilo_funnel.png  chart_5_em_vs_ch.png")

# ─────────────────────────────────────────────
# 9. Export to Excel
# ─────────────────────────────────────────────
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

EXCEL_PATH = 'espace_mittelland_report.xlsx'

# Sheet 1: Summary
summary_df = pd.DataFrame({
    'Metric': [
        'Reference Date',
        'Total Population (Switzerland)',
        'Total Population (Espace Mittelland)',
        'Population with valid age data',
        'Economically Active Persons',
        'Employed Persons',
        'ILO Unemployed',
        'ILO Unemployment Rate (%)',
    ],
    'Value': [
        '2024-06-01',
        population_ch_total,
        population_em,
        population_em_valid,
        economically_active,
        employed_count,
        int(unemployed_ilo),
        round(unemployment_rate, 2),
    ]
})

# Sheet 0: Data Quality
dq_df = pd.DataFrame({
    'Issue': [
        'Raw data rows',
        'Invalid canton (foreign countries)',
        'Invalid age (parse failure / negative / >120)',
        "job_looking_end = '10010-12-31' (invalid sentinel, NaT after coerce)",
        'has_job=0 && available_for_job=NaN (availability unknown — included in population, excluded from ILO count)',
        'Canton recovery via PLZ (restored to valid canton)',
    ],
    'Count': [
        len(df),
        issues['invalid_canton'],
        issues['invalid_age'],
        issues['invalid_job_end_sentinel'],
        5,
        len(df_recovered),
    ]
})

# Sheet 2: ILO Filter Funnel
funnel_df = pd.DataFrame({
    'Filter Step': [
        'Total Espace Mittelland records',
        '[excl] Sentinel (invalid job_end = 10010-12-31)',
        '1. Age 15-74',
        '2. Not employed (has_job=0)',
        '3. Active search (previous 4 weeks)',
        '4. Available for work',
        '-> ILO Unemployed (all criteria met)',
    ],
    'Count': [
        len(df_em),
        int(sentinel_em.sum()),
        int(cond_age.sum()),
        int(cond_no_job.sum()),
        int(cond_looking.sum()),
        int(cond_avail.sum()),
        int(df_em['ilo_unemployed'].sum()),
    ]
})

with pd.ExcelWriter(EXCEL_PATH, engine='openpyxl') as writer:
    dq_df.to_excel(writer, sheet_name='Data Quality', index=False)
    summary_df.to_excel(writer, sheet_name='Summary', index=False)
    canton_summary.to_excel(writer, sheet_name='Canton Breakdown (Espace Mittelland)', index=False)
    all_canton_summary.to_excel(writer, sheet_name='All Cantons + CH Total', index=False)
    funnel_df.to_excel(writer, sheet_name='ILO Filter Funnel', index=False)

# Style the workbook
wb = load_workbook(EXCEL_PATH)

HEADER_FILL  = PatternFill('solid', fgColor='003366')
HEADER_FONT  = Font(bold=True, color='FFFFFF')
ALT_FILL     = PatternFill('solid', fgColor='EAF2FF')
BORDER_SIDE  = Side(style='thin', color='AAAAAA')
CELL_BORDER  = Border(left=BORDER_SIDE, right=BORDER_SIDE,
                      top=BORDER_SIDE, bottom=BORDER_SIDE)

def style_sheet(ws):
    # Header row
    for cell in ws[1]:
        cell.fill   = HEADER_FILL
        cell.font   = HEADER_FONT
        cell.alignment = Alignment(horizontal='center', vertical='center')
        cell.border = CELL_BORDER

    # Data rows: alternate shading + border
    for row_idx, row in enumerate(ws.iter_rows(min_row=2), start=2):
        fill = ALT_FILL if row_idx % 2 == 0 else PatternFill()
        for cell in row:
            cell.fill   = fill
            cell.border = CELL_BORDER
            cell.alignment = Alignment(horizontal='center', vertical='center')

    # Auto-fit column width
    for col in ws.columns:
        max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = max_len + 4

for sheet_name in wb.sheetnames:
    style_sheet(wb[sheet_name])

# Embed charts into relevant sheets
from openpyxl.drawing.image import Image as XLImage
import os

def embed_image(ws, path, anchor, width, height):
    img = XLImage(path)
    img.width  = width
    img.height = height
    ws.add_image(img, anchor)

embed_image(wb['Summary'],              '_chart_composition.png', 'D2',  700, 180)
embed_image(wb['Canton Breakdown (EM)'], '_chart_canton_em.png',   'H2',  700, 280)
embed_image(wb['ILO Filter Funnel'],    '_chart_funnel.png',      'D2',  700, 280)

wb.save(EXCEL_PATH)

# Clean up temp chart files
for f in ['_chart_canton_em.png', '_chart_funnel.png', '_chart_composition.png']:
    os.remove(f)

print(f"-> Excel report saved: {EXCEL_PATH}")
