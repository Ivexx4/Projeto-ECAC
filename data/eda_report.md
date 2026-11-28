# Exploratory Data Analysis Report

## Dataset Overview

| Dataset | Rows | Columns | Key Variables |
|---------|------|---------|---------------|
| `metadata.csv` | 1,348 | 27 | Audio_Song, Lyric_Song, Quadrant (target), AllMusic metadata, tags, weights |
| `av_values.csv` | 1,323 | 4 | Audio_Song, Lyric_Song, Arousal, Valence |
| **Merged** | 1,348 | 29 | All metadata + Arousal/Valence |

**Target Variable (Quadrant) Distribution:**
- Q1 (High Arousal, High Valence): 536 (39.8%)
- Q3 (Low Arousal, Low Valence): 512 (38.0%)
- Q2 (High Arousal, Low Valence): 169 (12.5%)
- Q4 (Low Arousal, High Valence): 131 (9.7%)

---

## 1. Column-by-Column Description

### Identifier Columns

| Column | Type | Nulls | Unique | Description |
|--------|------|-------|--------|-------------|
| `Audio_Song` | string | 0 (0%) | 1,323 | Audio excerpt identifier. Two formats: `MT000...` (1,259 rows) and `A...` (89 rows). 25 duplicates found (same audio, different rows). |
| `Lyric_Song` | string | 0 (0%) | 1,323 | Lyrics file identifier. Matches `Audio_Song` for MT format; different for A format (e.g., `A071-70` vs `L121-70`). Same 25 duplicates as Audio_Song. |
| `AllMusic Id` | string | 0 (0%) | 1,320 | AllMusic catalogue track ID. 4 rows have value `"not_found"` (all A-format rows with mostly missing metadata). |

### Target & Source Columns

| Column | Type | Nulls | Unique | Description |
|--------|------|-------|--------|-------------|
| `Quadrant` | string | 0 (0%) | 4 | **Target variable.** Russell's circumplex quadrant: Q1=high arousal/high valence, Q2=high arousal/low valence, Q3=low arousal/low valence, Q4=low arousal/high valence. |
| `AllMusic Extraction Date` | string | 0 (0%) | 2 | Collection run: `"Old"` (1,222 rows) or `"New"` (126 rows). **Zero mutual information with Quadrant (MI=0.000).** |
| `Artist` | string | 0 (0%) | 835 | Performing artist. Consistent spelling per artist. Top: Billie Holiday (22), Ella Fitzgerald (14), The Beatles (13). **MI=0.244** — some artists associated with specific quadrants. |
| `Title` | string | 0 (0%) | 1,294 | Track title. **MI=0.049** — weak predictive power. |

### AllMusic Metadata

| Column | Type | Nulls | Unique | Description |
|--------|------|-------|--------|-------------|
| `Relevance` | float64 | 248 (18.4%) | 1,079 | AllMusic query relevance score. Range: 1.01–1.84, mean=1.07. **MI=0.183** — moderately predictive. Higher relevance slightly more common in Q1. |
| `Year` | string | 196 (14.5%) | 614 | Release date from AllMusic. **Mixed formats:** `DD/MM/YYYY` (e.g., `27/07/2004`) and `YYYY-??-??` (e.g., `1989-??-??`). **MI=0.100** — release era correlates with quadrant. |
| `LowestYear` | string | 506 (37.5%) | 463 | Earliest release date found. Same mixed formats as Year. **MI=0.050** — weaker than Year. |
| `Duration` | float64 | 278 (20.6%) | 322 | **Severely corrupted.** Intended: track duration in seconds. Actual: median ~200s (reasonable), but 73 values > 1,000s (up to 505,000s ≈ 5.8 days!), 24 negative values (-1.0). **MI=0.019** — nearly useless in current state. |
| `ActualYear` | string | 309 (22.9%) | 71 | Release year used by dataset authors (4-digit). 13 rows have value `9999` (placeholder for unknown). **MI=0.063** — some predictive power. |

### Tag Columns (Comma-Separated Lists)

| Column | Type | Nulls | Unique | Description |
|--------|------|-------|--------|-------------|
| `Moods` | string | 126 (9.3%) | 1,020 | Mood tags from **reduced** AllMusic vocabulary. Subset of MoodsAll. |
| `MoodsAll` | string | 23 (1.7%) | 1,151 | Mood tags from **complete** AllMusic vocabulary. **MI=0.686** — **strongest metadata predictor** of quadrant. |
| `MoodsAllWeights` | string | 26 (1.9%) | 854 | Weights for each MoodsAll tag (same order, same count). Mostly 5s, 7s, 9s. **MI=0.184**. **11 rows have count mismatch** with MoodsAll. |
| `Genres` | string | 172 (12.8%) | 196 | Genre tags. Top: Pop/Rock (281), Country (102), R&B (63). **MI=0.253** — strong predictor. |
| `GenreWeights` | string | 22 (1.6%) | 110 | Weights for Genres. Mostly single values (9, 8, 7, 5) or pairs (5,5; 9,9). **MI=0.069**. **12 rows have count mismatch** with Genres. |
| `Themes` | string | 191 (14.2%) | 899 | Theme tags. **MI=0.457** — very strong predictor. |
| `ThemeWeights` | string | 191 (14.2%) | 320 | Weights for Themes. **MI=0.095**. **11 rows have count mismatch** with Themes. |
| `Styles` | string | 135 (10.0%) | 770 | Style tags. **MI=0.429** — very strong predictor. |
| `StyleWeights` | string | 135 (10.0%) | 323 | Weights for Styles. **MI=0.102**. **11 rows have count mismatch** with Styles. |

### Appearance & Sample Columns

| Column | Type | Nulls | Unique | Description |
|--------|------|-------|--------|-------------|
| `AppearancesTrackIDs` | string | 188 (13.9%) | 1,137 | Other AllMusic track IDs for same recording. **MI=0.038** — weak. |
| `AppearancesAlbumIDs` | string | 188 (13.9%) | 1,097 | Album IDs for each AppearancesTrackIDs entry. **MI=0.109** — modest. |
| `Sample` | float64 | 126 (9.3%) | 2 | Whether 30-sec sample available: 1.0 (1,213), 0.0 (9), NaN (126). **MI=0.000** — **constant for practical purposes** (99.3% are 1.0). |
| `SampleURL` | string | 135 (10.0%) | 1,190 | URL where excerpt retrieved. **MI=0.029** — weak. |

### Derived Count Columns

| Column | Type | Nulls | Unique | Description |
|--------|------|-------|--------|-------------|
| `num_Genres` | float64 | **1,338 (99.3%)** | 3 | Number of genre tags. Only 10 non-null values (0, 1, 2). **MI=0.000** — **effectively empty**. |
| `num_MoodsAll` | float64 | **1,338 (99.3%)** | 8 | Number of MoodsAll tags. Only 10 non-null values (0–23). **MI=0.000** — **effectively empty**. |

### Ground Truth (from av_values.csv)

| Column | Type | Nulls | Unique | Description |
|--------|------|-------|--------|-------------|
| `Arousal` | float64 | 0 (0%) | Continuous | Arousal score [0,1]. **MI=0.928** — **near-perfect predictor** of Quadrant (by definition). Q1/Q2 high (~0.6), Q3/Q4 low (~0.35). |
| `Valence` | float64 | 0 (0%) | Continuous | Valence score [0,1]. **MI=0.926** — **near-perfect predictor** of Quadrant (by definition). Q1/Q4 high (~0.74), Q2/Q3 low (~0.29). |

---

## 2. Data Quality Issues

### 2.1 Completely/Effectively Empty Columns

| Column | Null % | Assessment |
|--------|--------|------------|
| `num_Genres` | 99.3% | **Effectively empty** — only 10 non-null rows |
| `num_MoodsAll` | 99.3% | **Effectively empty** — only 10 non-null rows |

These columns should be **dropped** — they contain no usable information.

### 2.2 Constant / Near-Constant Columns

| Column | Unique Values | Assessment |
|--------|---------------|------------|
| `AllMusic Extraction Date` | 2 (Old/New) | **Zero MI with Quadrant** — no predictive value |
| `Sample` | 2 (1.0, 0.0/NaN) | **99.3% are 1.0** — effectively constant; zero MI |
| `num_Genres` | 3 (NaN, 0, 1, 2) | Effectively empty (see above) |
| `num_MoodsAll` | 8 (NaN + 7 values) | Effectively empty (see above) |

### 2.3 Columns Measuring Something Different from Their Name

| Column | Intended Meaning | Actual Content | Issue |
|--------|------------------|----------------|-------|
| `Duration` | Track duration in seconds | **Corrupted**: median ~200s (OK), but 73 values > 1,000s (up to 505,000s), 24 values = -1.0 | Values appear to be in **milliseconds** for some rows (e.g., 154,000 ≈ 154s), but others are wildly off. Mixed units / corruption. |
| `Year` | Release date (YYYY-MM-DD) | **Mixed formats**: `DD/MM/YYYY` and `YYYY-??-??` | Inconsistent format makes parsing difficult |
| `LowestYear` | Earliest release (DD/MM/YYYY) | Same mixed formats as `Year` | Same issue |
| `ActualYear` | 4-digit release year | Contains `9999` as placeholder for unknown (13 rows) | Should be NaN, not 9999 |
| `num_Genres` | Count of genre tags | 99.3% NaN | Not computed for most rows |
| `num_MoodsAll` | Count of MoodsAll tags | 99.3% NaN | Not computed for most rows |
| `Moods` | Reduced vocabulary moods | In some rows **identical to MoodsAll** (e.g., Row 1, Row 3) | Not actually "reduced" for all rows |
| `GenreWeights` | Weights for Genres | **12 rows**: count mismatch with Genres | Data integrity issue |
| `ThemeWeights` | Weights for Themes | **11 rows**: count mismatch with Themes | Data integrity issue |
| `StyleWeights` | Weights for Styles | **11 rows**: count mismatch with Styles | Data integrity issue |
| `MoodsAllWeights` | Weights for MoodsAll | **11 rows**: count mismatch with MoodsAll | Data integrity issue |

### 2.4 Duplicate Rows

- **25 duplicate Audio_Song values** (50 rows total) — same audio excerpt appears twice with identical metadata
- These are **exact duplicates** across all columns
- Should be deduplicated (keep first)

### 2.5 Identifier Format Inconsistency

- **MT format** (1,259 rows): `Audio_Song == Lyric_Song` (e.g., `MT0002007417`)
- **A format** (89 rows): Different prefixes (`A039` vs `L089`, `A153-130` vs `L043-130`)
- A-format rows have **much sparser metadata** (mostly NaN for Year, Genres, Duration, etc.)
- 4 A-format rows have `AllMusic Id = "not_found"`

---

## 3. Predictive Power of Each Column for Quadrant

### Mutual Information (MI) Scores

| Rank | Column | MI Score | Type | Assessment |
|------|--------|----------|------|------------|
| 1 | `Arousal` | **0.928** | numeric | **Definitional** — Quadrant derived from Arousal/Valence |
| 2 | `Valence` | **0.926** | numeric | **Definitional** — Quadrant derived from Arousal/Valence |
| 3 | `MoodsAll` | **0.686** | categorical | **Excellent** — complete mood vocabulary strongly predicts quadrant |
| 4 | `Moods` | **0.683** | categorical | **Excellent** — reduced mood vocabulary nearly as good |
| 5 | `Themes` | **0.457** | categorical | **Very Strong** — theme tags highly predictive |
| 6 | `Styles` | **0.429** | categorical | **Very Strong** — style tags highly predictive |
| 7 | `Genres` | **0.253** | categorical | **Strong** — genre predicts quadrant well |
| 8 | `Artist` | **0.244** | categorical | **Moderate** — some artists associated with quadrants |
| 9 | `MoodsAllWeights` | **0.184** | categorical | **Moderate** — weights add some info beyond tags |
| 10 | `Relevance` | **0.183** | numeric | **Moderate** — higher relevance slightly more Q1 |
| 11 | `StyleWeights` | **0.102** | categorical | **Weak** |
| 12 | `AppearancesAlbumIDs` | **0.109** | categorical | **Weak** |
| 13 | `Year` | **0.100** | categorical | **Weak** — release era has some signal |
| 14 | `ThemeWeights` | **0.095** | categorical | **Weak** |
| 15 | `GenreWeights` | **0.069** | categorical | **Very Weak** |
| 16 | `ActualYear` | **0.063** | categorical | **Very Weak** |
| 17 | `AllMusic Id` | **0.059** | categorical | **Very Weak** (mostly unique IDs) |
| 18 | `Lyric_Song` | **0.056** | categorical | **Very Weak** (mostly unique IDs) |
| 19 | `Audio_Song` | **0.054** | categorical | **Very Weak** (mostly unique IDs) |
| 20 | `LowestYear` | **0.050** | categorical | **Very Weak** |
| 21 | `Title` | **0.049** | categorical | **Very Weak** |
| 22 | `AppearancesTrackIDs` | **0.038** | categorical | **Negligible** |
| 23 | `SampleURL` | **0.029** | categorical | **Negligible** |
| 24 | `Duration` | **0.019** | numeric | **Negligible** (corrupted data) |
| 25 | `AllMusic Extraction Date` | **0.000** | categorical | **Zero** — no relationship |
| 26 | `Sample` | **0.000** | numeric | **Zero** — effectively constant |
| 27 | `num_Genres` | **0.000** | numeric | **Zero** — effectively empty |
| 28 | `num_MoodsAll` | **0.000** | numeric | **Zero** — effectively empty |

### Quadrant Means for Key Continuous Variables

| Quadrant | Arousal | Valence | Relevance | Duration (median) |
|----------|---------|---------|-----------|-------------------|
| Q1 (High A, High V) | 0.622 | 0.771 | 1.100 | 197s |
| Q2 (High A, Low V) | 0.573 | 0.297 | 1.033 | 212s |
| Q3 (Low A, Low V) | 0.367 | 0.291 | 1.049 | 202s |
| Q4 (Low A, High V) | 0.342 | 0.707 | 1.069 | 194s |

---

## Summary & Recommendations

### Columns to Drop
1. `num_Genres` — 99.3% null, zero MI
2. `num_MoodsAll` — 99.3% null, zero MI
3. `AllMusic Extraction Date` — zero MI
4. `Sample` — effectively constant, zero MI

### Columns Needing Cleaning/Transformation
1. **`Duration`** — Critical: fix units (likely ms vs s), handle -1.0 and extreme outliers
2. **`Year` / `LowestYear` / `ActualYear`** — Parse mixed formats; replace 9999 with NaN
3. **Tag/Weight columns** — Fix 11-12 count mismatches per pair
4. **Deduplicate** — Remove 25 duplicate Audio_Song rows

### Best Predictive Features (excluding Arousal/Valence)
1. **MoodsAll** (MI=0.686) — use as primary metadata feature
2. **Moods** (MI=0.683) — alternative if reduced vocabulary preferred
3. **Themes** (MI=0.457) — strong complementary signal
4. **Styles** (MI=0.429) — strong complementary signal
5. **Genres** (MI=0.253) — moderate signal
6. **Artist** (MI=0.244) — moderate signal (high cardinality, needs encoding)

### Modeling Note
Since **Arousal and Valence are the ground truth** used to derive Quadrant (Q1: A>0.5, V>0.5; Q2: A>0.5, V<0.5; etc.), any model using them will achieve near-perfect accuracy. For a meaningful metadata-only classification task, **exclude Arousal and Valence** and use only the AllMusic metadata columns.