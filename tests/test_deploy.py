import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_deployment_templates_share_labels_and_match_autoscaler_metric():
    directory = ROOT / "deploy/kubernetes"
    namespace, deployment, service = yaml.safe_load_all((directory / "vllm.yaml").read_text())
    monitor = yaml.safe_load((directory / "servicemonitor.yaml").read_text())
    hpa = yaml.safe_load((directory / "hpa.yaml").read_text())
    adapter = yaml.safe_load((directory / "adapter-values.yaml").read_text())
    labels = deployment["spec"]["template"]["metadata"]["labels"]
    assert labels == service["spec"]["selector"] == monitor["spec"]["selector"]["matchLabels"]
    assert hpa["spec"]["scaleTargetRef"]["name"] == deployment["metadata"]["name"]
    metric = hpa["spec"]["metrics"][0]["external"]["metric"]["name"]
    assert metric == adapter["rules"]["external"][0]["name"]["as"]
    for path in (ROOT / "deploy/chaos").glob("*.yaml"):
        chaos = yaml.safe_load(path.read_text())
        assert chaos["spec"]["selector"]["namespaces"] == [namespace["metadata"]["name"]]
        assert chaos["spec"]["selector"]["labelSelectors"] == labels


def test_dashboard_panels_reference_provisioned_datasource():
    directory = ROOT / "deploy/observability"
    dashboard = json.loads((directory / "dashboard.json").read_text())
    datasource = yaml.safe_load((directory / "datasources.yml").read_text())
    compose = yaml.safe_load((directory / "compose.yaml").read_text())
    assert set(compose["services"]) == {"fixture", "prometheus", "grafana"}
    assert len(dashboard["panels"]) == 6
    assert all(
        panel["datasource"]["uid"] == datasource["datasources"][0]["uid"]
        for panel in dashboard["panels"]
    )


def test_chaos_record_selects_first_injection_and_last_release():
    from runpy import run_path

    event_time = run_path(str(ROOT / "deploy/chaos/record.py"))["event_time"]
    events = []
    for injection, release in [("04", "35"), ("08", "36")]:
        events.append(
            {
                "events": [
                    {"type": "Failed", "operation": "Apply", "timestamp": "1970-01-01T00:00:01Z"},
                    {
                        "type": "Succeeded",
                        "operation": "Apply",
                        "timestamp": f"1970-01-01T00:00:{injection}Z",
                    },
                    {
                        "type": "Succeeded",
                        "operation": "Recover",
                        "timestamp": f"1970-01-01T00:00:{release}Z",
                    },
                ]
            }
        )
    status = {"status": {"experiment": {"containerRecords": events}}}
    assert event_time(status, "Apply") == 4
    assert event_time(status, "Recover") == 36
