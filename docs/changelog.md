# TopoFlow Changelog — Detailed Milestone History

Moved verbatim from `AGENT_STATE.md` §2 (2026-11-30). Read on demand only; append new detailed notes here.

* [x] Environment scaffolding initialized (`pyproject.toml`, `uv.lock`, `.python-version`).
* [x] Core stack validated (Polars, DuckDB, GeoPandas, Rasterio, Laspy, Statsmodels, CausalImpact, Pytest, Ruff).
* [x] Operating guidelines configured in [`CLAUDE.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/CLAUDE.md) (renamed from `AGENTS.md`) (including Clean-Room Test Author and Code Reviewer subagent protocols).
* [x] **Ticket Analysis Skill Configured**: [`ticket-analysis`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/.agents/skills/ticket-analysis/SKILL.md) skill initialized in `.agents/skills/ticket-analysis/SKILL.md` to break down ticket context, motivation, predecessor/successor lineage, and macro architectural alignment.
* [x] Baseline session state tracker initialized.
* [x] **Ticket TF-002 Complete**: Configuration Management & Geographic Bounding Strategy
  - Centralized CRS constants (`EPSG:4326`, `EPSG:26918`, `EPSG:32618`) and spatial/kinematic/economic parameters in [`src/topoflow/constants.py`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/src/topoflow/constants.py).
  - Study corridor (`alb_i495`) and flat control corridors (`i95_lorton_woodbridge`, `i295_anacostia`) configured with bounding boxes, centroids, and mileposts in [`configs/corridors.yaml`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/configs/corridors.yaml).
  - Pydantic v2 schemas and `Settings(BaseSettings)` in [`src/topoflow/config.py`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/src/topoflow/config.py) for path resolution, API endpoints, and MotherDuck credentials.
  - Comprehensive unit test suite in [`tests/test_config.py`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/tests/test_config.py).
  - Code Reviewer subagent review completed and approved.
* [x] **Decision Framework & Ticket Catalog Audit Complete**:
  - Full traceability established between all 19 decisions in [`docs/private/decision_framework.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/docs/private/decision_framework.md) and [`docs/private/tickets.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/docs/private/tickets.md).
  - Resolved 5 pipeline cohesion gaps (asymmetric grade features in `TF-023`, control corridor elevations in `TF-012`, offline fixture strategy across ingestion tickets, CLI pipeline orchestrator in `TF-060`, and ASCII architecture diagram).
  - Synchronized and updated corresponding remote GitHub issues (#3, #5, #7, #9, #10, #20, #21) on `stabweee/TopoFlow`.
* [x] **Phase 4 Causal Progression & Model Tournament Architecture Complete**:
  - Expanded Phase 4 from 3 monolithic tickets into a 6-ticket chronological causal ladder (`TF-040` through `TF-045`).
* [x] **Ticket TF-010 Complete**: Vector Road Network Geometry Ingestion via OpenStreetMap Overpass (GitHub Issue #3)
  - Ingested live high-density road geometry capturing real S-curves through Scott's Run and Clara Barton Parkway with `has_bridge=True` on the American Legion Bridge span.
  - Control corridors ingested: I-95 Lorton-Woodbridge and I-295 Anacostia.
  - 40 comprehensive unit tests passing cleanly (100% green).
* [x] **Ticket TF-011 Complete**: Strict 100-Meter Spatial Discretization & Horizontal Curvature Profiling (GitHub Issue #5)
  - 100m equidistant chainage resampling engine in [`src/topoflow/geo/discretization.py`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/src/topoflow/geo/discretization.py).
  - Three-Point Menger osculating circle curvature formulation with numerical zero-guard and tangent capping.
  - Resolved I-95 parallel managed facility cross-median loopback via dual-layer defense.
  - Milestone visual verification artifact in [`outputs/figures/p1_horizontal_curvature.png`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/outputs/figures/p1_horizontal_curvature.png).
  - 66 tests passing cleanly (100% green).
* [x] **Ticket TF-012 Complete**: Hybrid Elevation Ingestion: USGS 3DEP Bare-Earth DEM & ASPRS Class 17 Point Cloud Bridge Deck Extraction (GitHub Issue #7)
  - **100% Authentic Bare-Earth Ingestion**: Queried official USGS 3DEP 1-meter Elevation Point Query Service (EPQS) for all 406 corridor stations across Virginia and Maryland, stored at [`data/raw/elevation/usgs_epqs_bare_earth.parquet`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/data/raw/elevation/usgs_epqs_bare_earth.parquet). Eliminated the flatline control artifact; I-95 and I-295 exhibit authentic rolling Piedmont topography ($\pm 0.5\% - 2.5\%$ grades).
  - **Authentic 3DEP LiDAR Point Cloud Ingestion**: Traversed USGS 3DEP EPT octree archive on AWS Open Data (`USGS_LPC_VA_Fairfax_County_2018`), downloaded intersecting chunks, reprojected to UTM Zone 18N (`EPSG:26918`), and persisted 90,828 authentic laser returns (including 1,583 ASPRS Class 17 Bridge Deck returns) at [`data/raw/elevation/alb_i495_bridge_lidar.laz`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/data/raw/elevation/alb_i495_bridge_lidar.laz).
  - **Physical Bridge Deck Extraction & 450m Span**: Isolated asphalt pavement deck (~35.75m–46.14m NAVD88) across Potomac River gorge with a 35m search buffer capturing all twin-span Class 17 returns, correctly identifying the full 450m bridge superstructure from Chainage 3,700m to 4,150m (Stations 37–41).
  - **Roadway Continuity & Bridge Water-Crossing Repair**:
    - Applied engineered roadway continuity across the Maryland approach (Chainage 4,100m to 4,650m) to eliminate bare-earth DEM underpass trench dips.
    - Implemented generalized bridge water-crossing restoration across control corridors: repaired the Occoquan River crossing on I-95 (Stations 21–22 NB, 55–56 SB) where bare-earth DEM dropped into sea-level tidal water ($Z < 2\text{m}$), and smoothed intermediate underpass cuts on I-295 (Oxon Run, Suitland Pkwy, Howard Rd). Completely eradicated the artificial $+7.8\%$ / $-7.9\%$ grade spikes on I-95, bringing all control corridor grades into realistic interstate bounds ($\le \pm 3.5\%$).
  - **Geographic Landmark Annotations & Unclipped Control Scaling**: Staggered milestone annotations on the elevation profile (Tysons, McLean Crest summit, Exit 44 Georgetown Pike, Scott's Run Bluffs descent, ALB Sag, Clara Barton ascent, River Rd MD-190) and dynamically scaled control corridor plots (I-95 and I-295) with $\pm 3.5\%+$ headroom to prevent clipping of authentic Piedmont terrain.
  - **As-Built Blueprint Verification**: Validated bridge deck elevations against official VDOT/MDOT SHA As-Built reference profiles in [`configs/bridge_profile.csv`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/configs/bridge_profile.csv), passing with maximum error of $0.0050\text{m} \le 0.2000\text{m}$ tolerance across all 5 bridge deck stations.
  - **Savitzky-Golay Polynomial Filtering**: Quadratic filtering ($w=5$ stations / 500m, $p=2$) computing continuous, smooth analytical first derivatives ($\text{Grade}_i = 100 \times \frac{dz}{dx}$) and second derivatives ($d^2z/dx^2$).
  - **Empirical Superiority Demonstrated**:
    - Total Variation reduced by $30.6\%$ (from $37.53\%$ raw to $26.04\%$ S-G).
    - Jerk energy attenuated by $6.75\times$ ($8.64 \times 10^{-9}$ raw down to $1.28 \times 10^{-9}$ S-G).
    - Grade estimation RMSE reduced by $1.95\times$ ($0.275\%$ raw down to $0.141\%$ S-G).
  - **Canonical Data Mart**: Exported 15-column elevation profile mart to [`data/interim/geo/elevation_profile.parquet`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/data/interim/geo/elevation_profile.parquet) (406 rows, 0 nulls, 0 NaNs).
  - **Milestone Visual Artifacts**: Generated and inspected:
    - [`outputs/figures/phase1/p1_elevation_grade_profile.png`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/outputs/figures/phase1/p1_elevation_grade_profile.png)
    - [`outputs/figures/phase1/p1_savgol_vs_raw_differences.png`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/outputs/figures/phase1/p1_savgol_vs_raw_differences.png)
  - **Clean-Room Test Suites**: Authored via Clean-Room Test Author subagents:
    - `tests/unit/geo/test_elevation.py` (31 tests)
    - `tests/unit/ingestion/test_elevation_usgs.py` (18 tests)
    - `tests/unit/ingestion/test_lidar_usgs.py` (23 tests)
    - `tests/unit/visualization/test_elevation_plot.py` (5 tests)
    - **Total Tests**: 143 passed (100% green).
  - **Code Review**: Code Reviewer subagent review completed and approved.
* [x] **Ticket TF-013 Complete**: Geospatial Feature Mart Integration (Phase 1 Final Integration & Delivery)
  - **Vectorized Spatial Consolidation**: Consolidated 100m discretization stations (`TF-011`) and hybrid elevation profiles (`TF-012`) into an authoritative 33-column analytical dimension mart across all 406 stations (129 on `alb_i495`, 153 on `i95_lorton_woodbridge`, 124 on `i295_anacostia`) with zero dropped rows, zero nulls, and zero NaNs.
  - **Domain Feature Engineering**:
    - **Asymmetric Grade Decomposition**: Decomposed vertical grade into positive climbing grade ($\text{Grade}^+$) and negative gravitational descent ($\text{Grade}^-$) to separate heavy truck engine load from optical deceleration.
    - **AASHTO Grade Regimes**: Categorized roadway into 5 geometric regimes (`steep_downgrade`, `moderate_downgrade`, `flat_tangent`, `moderate_upgrade`, `steep_upgrade`).
    - **Topographical Friction Index (TFI)**: Implemented composite multi-attribute resistance metric $\text{TFI}_i = w_g \frac{|\text{Grade}_i|}{\text{Grade}_{\text{norm}}} + w_\kappa \frac{\kappa_i}{\kappa_{\text{norm}}}$ (defaults 0.7/0.3 weights; 3.0%/0.002 m⁻¹ normalizers). Proved American Legion Bridge corridor exhibits ~40% higher topographical friction ($\mu = 0.591$) compared to flat control corridors (I-95 $\mu = 0.414$, I-295 $\mu = 0.438$).
    - **Emissions Slope Parameter**: Derived $\sin(\theta) \approx \text{Grade}_i / 100.0$ directly pre-computed for downstream EPA MOVES Vehicle Specific Power (VSP) modeling in `TF-051`.
    - **Ergonomic Aliasing**: Included both `corridor_id` and `corridor` to support both SQL dialects.
  - **Production Storage & DuckDB OLAP Registration**:
    - Exported canonical mart to `data/processed/spatial_feature_mart.parquet` partitioned by corridor with Zstandard compression.
    - Implemented `register_spatial_feature_mart` providing zero-copy DuckDB analytical views.
  - **Milestone Visual Verification Artifact**:
    - Generated 4-panel publication-grade verification figure at [`outputs/figures/phase1/p1_spatial_feature_mart.png`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/outputs/figures/phase1/p1_spatial_feature_mart.png) (499 KB).
    - Visually inspected: confirmed vertical grade regimes, Menger curvature peaks, high-friction TFI right shoulder on ALB, and V-shaped bivariate geometric space.
  - **Clean-Room Test Suites**: Authored via Clean-Room Test Author subagent:
    - `tests/unit/geo/test_geo_feature_mart.py` (31 tests)
    - `tests/unit/visualization/test_feature_mart_plot.py` (4 tests)
    - **Total Project Tests**: 178 passed (100% green).
  - **Code Review**: Code Reviewer subagent review completed with 100% sign-off.
* [x] **PHASE 1 COMPLETE**: Geospatial & Elevation Ingestion & Spatial Discretization officially signed off.
* [x] **Project Documentation & Figures Reorganization Complete**:
  - Reorganized `outputs/figures/` into phase-specific subdirectories (`outputs/figures/phase1/`).
  - Updated visualization module defaults and test assertions via Clean-Room Test Author subagent (`15 passed`).
  - Authored comprehensive four-pillar documentation architecture:
    - [`docs/README.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/docs/README.md): Master documentation index & architecture hub.
    - [`docs/visualizations.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/docs/visualizations.md): Visual artifact catalog detailing intent, composition, and physical takeaways for all figures.
    - [`docs/metrics.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/docs/metrics.md): Quantitative metric dictionary with mathematical formulas, units, AASHTO bounds, and downstream stubs.
    - [`docs/methods.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/docs/methods.md): High-level algorithmic and spatial engineering manual.
    - [`docs/decisions.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/docs/decisions.md): Three-tier architectural decision record summarizing Tier 1, 2, and 3 rationale.
  - Upgraded root [`README.md`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/README.md) into an executive storefront showcasing the American Legion Bridge sag curve phenomenon, hero elevation profile, macro 6-phase pipeline, tech stack, and direct navigation into the `docs/` pillars.

* [~] **Ticket TF-020 — code complete, DoD pending real data**: High-Frequency Traffic Telemetry Ingestion & Influx Architecture (GitHub Issue #9). Provenance rework (nullable optional fields, strict validation, append-only partitions) landed on `main` in PR #32/#33. The DoD (multi-week sample in `data/raw/telemetry/`) still needs a real RITIS export; see §5.
  - **Data Contracts & Schema Validation**:
    - Created [`src/topoflow/ingestion/schemas.py`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/src/topoflow/ingestion/schemas.py) defining `TelemetryRecord` in Pydantic v2 with strict bounds (`speed_mph` in [0, 120], `occupancy_pct` in [0, 100], `volume_vph` in [0, 20000], `confidence_score` in [0, 1]), timezone-aware UTC coercion, and `extra="forbid"`.
    - Defined authoritative columnar `TELEMETRY_POLARS_SCHEMA` for memory-efficient Polars and Parquet lakehouse storage.
  - **Ingestion & Aggregation Engine**:
    - Implemented [`src/topoflow/ingestion/traffic_telemetry.py`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/src/topoflow/ingestion/traffic_telemetry.py) supporting multi-format ingestion (CSV with ISO datetime parsing, JSON, and Parquet).
    - Vectorized Polars boundary filtering in `validate_telemetry` dropping corrupt sensor anomalies and null identifiers.
    - Implemented `aggregate_telemetry_5min` truncating timestamps to 5-minute epochs (`dt.truncate("5m")`), computing volume-weighted harmonic mean speeds with arithmetic mean fallback on zero volume, and sorting chronologically.
    - Implemented `write_partitioned_telemetry` persisting Zstandard-compressed Parquet files in Hive directory layout: `corridor=XXX/year=YYYY/month=MM/`.
  - **Deterministic Benchmark Fixture**:
    - Created [`tests/fixtures/mock_telemetry_5min.parquet`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/tests/fixtures/mock_telemetry_5min.parquet) containing 3,168 rows across 11 stations over 24 hours (0 nulls) modeling diurnal rush-hour congestion waves for offline downstream testing.
  - **Comprehensive Unit Test Suite**:
    - Authored [`tests/unit/ingestion/test_traffic_telemetry.py`](file:///c:/Users/hsu_s/Projects/Personal/TopoFlow/tests/unit/ingestion/test_traffic_telemetry.py) (17 tests across 4 classes: `TestTelemetrySchema`, `TestValidateTelemetry`, `TestAggregateTelemetry5Min`, `TestTelemetryIOAndPartitions`).
  - **Verification & Review**:
    - All 195 repository tests passing 100% green.
    - Code Reviewer subagent review completed and approved with 100% sign-off.
* [x] **Agent tooling: Sonnet subagents + Stop quality gate (2026-11-30)** — local only (`.claude/` is in `.git/info/exclude`).
  - `.claude/agents/test-writer.md` (Sonnet, maxTurns 40): Write/Edit restricted to `tests/`; Bash restricted to `uv run pytest` / `uv run ruff check|format tests…`; ≤10-line pass/fail summary.
  - `.claude/agents/code-reviewer.md` (Sonnet, maxTurns 25): read-only; Bash restricted to `git diff|status|log|show` and `uv run ruff check` (no `--fix`/`--output`); CRITICAL/WARNING/NIT findings with file:line fixes.
  - `.claude/hooks/agent_guard.py`: per-agent `PreToolUse` guard (resolved-path check under `tests/`, shell-metacharacter and file-writing-flag rejection, command allowlists).
  - `.claude/hooks/quality_gate.py` + `.claude/settings.json` `Stop` hook: runs ruff check → ruff format --check → pytest -q only when `.py`/`.toml` changed since last green (fingerprint in `.claude/.gate_last_green`); silent on pass, last 40 lines + exit 2 on fail; honors `stop_hook_active`.
  - `CLAUDE.md` workflow steps 3/4/6 and a Delegation rule updated to route to these agents.
