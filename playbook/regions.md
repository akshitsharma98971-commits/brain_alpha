# Regional Universes & Execution Scope

## 1. Supported Equity Scopes
- **Regions:** `USA`, `GLB`, `EUR`, `ASI`, `CHN`, `KOR`, `TWN`, `AMR`, `IND`, `DEU`, `GBR`
- **Delay:** `1` (D1 point-in-time)
- **Universes:** `TOP3000`, `TOP1000`, `TOP500`

## 2. Region-Specific Hygiene
- Always sync the catalog (`brainlab catalog sync --region <REGION> --universe <UNIVERSE>`) before researching a new region so field IDs, coverage, and types reflect that exact scope.
- Check transfer robustness from `TOP3000` -> `TOP1000` -> `TOP500` (`transfer_sharpe_min >= 1.0`) to confirm the alpha scales into institutional liquidity tiers.
