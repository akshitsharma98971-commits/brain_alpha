from brainlab.llm import AlphaIdea, CatalogField, CatalogOperator, SanitizedResearchContext
from brainlab.validation import evaluate_gates, load_thresholds, validate_idea


def _context(*, coverage=0.9, subcategory="quality", used_field_ids=None):
    return SanitizedResearchContext(
        theme="Quality",
        catalog_fields=[
            CatalogField(
                id="field_one",
                dataset="ds_one",
                category="fundamental",
                subcategory=subcategory,
                type="MATRIX",
                coverage=coverage,
                description="Catalog description",
            )
        ],
        operator_catalog=[
            CatalogOperator(name="rank", description="Cross sectional rank"),
            CatalogOperator(name="ts_sum", description="Time series sum"),
        ],
        used_field_ids=used_field_ids or [],
    )


def _idea(*, category="Regular", expression="rank(field_one)"):
    return AlphaIdea.model_validate(
        {
            "hypothesis": "A concise economic hypothesis.",
            "inefficiency": "Investors underreact to information.",
            "counterparty": "Short-horizon earnings traders.",
            "horizon": "Several months",
            "expected_sign": "Positive",
            "fields": ["field_one"],
            "expression": expression,
            "category_target": category,
            "settings": {
                "instrumentType": "EQUITY",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "language": "FASTEXPR",
                "neutralization": "SECTOR",
                "truncation": 0.02,
                "decay": 3,
                "pasteurization": "ON",
                "unitHandling": "VERIFY",
                "nanHandling": "ON",
            },
            "why_not_a_clone": "Different field family and economic mechanism.",
            "known_risks": [],
        }
    )


def test_static_validator_accepts_catalog_grounded_idea():
    result = validate_idea(_idea(), _context(), load_thresholds())

    assert result.passed
    assert result.operator_count == 1
    assert result.field_count == 1


def test_static_validator_returns_reasons_for_bad_window_and_denominator():
    result = validate_idea(
        _idea(expression="rank(field_one / ts_sum(field_one, 17))"),
        _context(),
        load_thresholds(),
    )
    codes = {issue.code for issue in result.issues}

    assert not result.passed
    assert "WINDOW_NOT_STANDARD" in codes
    assert "UNGUARDED_DENOMINATOR" in codes


def test_atom_fields_must_share_known_subcategory():
    result = validate_idea(_idea(category="Atom"), _context(subcategory=""), load_thresholds())

    assert "ATOM_SUBCATEGORY" in {issue.code for issue in result.issues}


def test_gate_evaluator_uses_strict_corr_and_soft_turnover_target():
    results = evaluate_gates(
        {
            "sharpe": 1.6,
            "fitness": 1.1,
            "turnover": 0.29,
            "margin": 5.5,
            "self_correlation": 0.5,
            "production_correlation": 0.65,
        },
        "Regular",
        load_thresholds(),
        platform_checks={
            "sub_universe_sharpe_check": True,
            "is_ladder_check": True,
            "concentrated_weight_check": True,
        },
    )
    by_code = {result.code: result for result in results}

    assert by_code["TURNOVER_TARGET"].passed is False
    assert by_code["TURNOVER_TARGET"].hard_gate is False
    assert by_code["TURNOVER_CAP"].passed is True
    assert by_code["MARGIN"].passed is True
    assert by_code["PRODUCTION_CORRELATION"].passed is False


def test_auto_repair_does_not_strip_unknown_fields():
    from brainlab.validation import auto_repair_idea

    idea = _idea(expression="rank(unknown_field)")
    data = idea.model_dump(by_alias=True)
    data["fields"] = ["unknown_field"]
    bad = idea.model_validate(data)
    assert auto_repair_idea(bad, _context(), load_thresholds()) is None


def test_powerpool_uses_platform_check_when_numeric_corr_absent():
    metrics = {
        "sharpe": 3.22,
        "turnover": 0.1757,
        "margin": 12.93,
        "self_correlation": None,
        "max_single_year_pnl_share": 0.16,
        "sub_universe_sharpe": 2.58,
    }
    thresholds = load_thresholds()
    passed_gates = evaluate_gates(
        metrics,
        "PowerPool",
        thresholds,
        platform_checks={
            "sub_universe_sharpe_check": True,
            "concentrated_weight_check": True,
            "power_pool_correlation_check": True,
        },
    )
    by_code = {g.code: g for g in passed_gates}
    assert by_code["SELF_CORRELATION"].passed is True
    assert by_code["SUB_UNIVERSE_SHARPE_RATIO"].passed is True

    failed_gates = evaluate_gates(
        metrics,
        "PowerPool",
        thresholds,
        platform_checks={
            "sub_universe_sharpe_check": True,
            "concentrated_weight_check": True,
            "power_pool_correlation_check": False,
        },
    )
    assert {g.code: g for g in failed_gates}["SELF_CORRELATION"].passed is False

    missing_gates = evaluate_gates(
        metrics,
        "PowerPool",
        thresholds,
        platform_checks={"sub_universe_sharpe_check": True, "concentrated_weight_check": True},
    )
    assert {g.code: g for g in missing_gates}["SELF_CORRELATION"].passed is None
