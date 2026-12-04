import pytest

from api.schemas.credit import CreditApplication
from smartlend.dashboard_support.components import kpi_card_html, pd_gauge, reasons_chart
from smartlend.dashboard_support.presets import PRESETS, api_from_state, state_from_api
from smartlend.dashboard_support.theme import BAD, GOOD, css, esc


def test_esc_blocks_html_injection():
    assert esc("<script>x</script>") == "&lt;script&gt;x&lt;/script&gt;"


def test_kpi_card_escapes_user_text():
    html = kpi_card_html("label", "<b>7</b>", "x&y")
    assert "<b>7</b>" not in html and "&lt;b&gt;" in html and "x&amp;y" in html


def test_css_has_no_unreplaced_tokens():
    assert "__" not in css()


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_pass_api_validation(name):
    CreditApplication(**PRESETS[name])


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_roundtrip_through_form_state(name):
    back = api_from_state(state_from_api(PRESETS[name]))
    assert back == PRESETS[name]


def test_reasons_chart_colours_by_sign_and_orders_bars():
    inc = [{"label": "A", "display_value": "1", "effect_log_odds": 0.8}]
    red = [{"label": "B", "display_value": "<2>", "effect_log_odds": -0.5}]
    fig = reasons_chart(inc, red)
    assert list(fig.data[0].marker.color) == [GOOD, BAD]          # sorted ascending: negative first
    assert "&lt;2&gt;" in fig.data[0].y[0]                         # labels are escaped


def test_gauge_zones_follow_thresholds():
    steps = pd_gauge(0.08, 0.0288, 0.1296).data[0].gauge.steps
    assert list(steps[0].range) == pytest.approx([0, 2.88])
    assert list(steps[1].range) == pytest.approx([2.88, 12.96])
    assert steps[2].range[1] == pytest.approx(50.0)                # axis max 50% when PD <= 50%