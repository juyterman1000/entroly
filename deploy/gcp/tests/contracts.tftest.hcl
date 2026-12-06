mock_provider "google" {}
mock_provider "helm" {}
variables {
  project_id                  = "entroly-test-project"
  domain                      = "api.example.com"
  admin_cidr                  = "203.0.113.1/32"
  notification_channels       = ["projects/entroly-test-project/notificationChannels/test"]
  phone_notification_channels = ["projects/entroly-test-project/notificationChannels/phone-test"]
}
run "production_contracts" {
  command = plan
  assert {
    condition     = google_container_cluster.main.enable_autopilot && google_container_cluster.main.deletion_protection
    error_message = "Production cluster must be managed and protected from accidental destruction."
  }
  assert {
    condition     = google_monitoring_slo.availability.goal == 0.995 && google_monitoring_slo.availability.rolling_period_days == 30
    error_message = "Availability objective must be 99.5% over rolling 30 days."
  }
  assert {
    condition     = !google_monitoring_alert_policy.burn["fast"].enabled && !google_monitoring_alert_policy.telemetry_missing.enabled
    error_message = "Unconfigured launch must remain disabled."
  }
  assert {
    condition     = strcontains(google_monitoring_alert_policy.burn["fast"].conditions[0].condition_prometheus_query_language[0].query, "> 0.0720") && strcontains(google_monitoring_alert_policy.burn["fast"].conditions[0].condition_prometheus_query_language[0].query, "[5m]")
    error_message = "Fast burn must evaluate both 1h and 5m at 14.4 times the error budget."
  }
  assert {
    condition     = strcontains(google_monitoring_alert_policy.burn["slow"].conditions[0].condition_prometheus_query_language[0].query, "> 0.0300") && strcontains(google_monitoring_alert_policy.burn["slow"].conditions[0].condition_prometheus_query_language[0].query, "[30m]")
    error_message = "Slow burn must evaluate both 6h and 30m at 6 times the error budget."
  }
  assert {
    condition     = google_monitoring_slo.latency.goal == 0.95 && length(google_monitoring_alert_policy.latency.notification_channels) == 2
    error_message = "Latency SLO and a phone-backed alert destination are required."
  }
  assert {
    condition     = helm_release.argocd.version == "10.20.4" && length(google_secret_manager_secret.api) == 2
    error_message = "Argo CD and managed secrets must be represented in infrastructure code."
  }
}
