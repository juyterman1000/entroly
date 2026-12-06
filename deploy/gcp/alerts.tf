locals {
  # Restrict the SLI to this workload. Never combine unrelated clusters.
  selector = "namespace=\"entroly-production\",cluster=\"${local.cluster_name}\""
  burn_windows = {
    fast = { long = "1h", short = "5m", burn = 14.4 }
    slow = { long = "6h", short = "30m", burn = 6 }
  }
}
resource "google_monitoring_custom_service" "api" {
  service_id   = "entroly-api"
  display_name = "Entroly hosted optimization API"
  depends_on   = [google_project_service.api]
}
resource "google_monitoring_slo" "availability" {
  service             = google_monitoring_custom_service.api.service_id
  slo_id              = "availability-995"
  display_name        = "99.5% valid optimization requests succeed over 30 days"
  goal                = 0.995
  rolling_period_days = 30
  request_based_sli {
    good_total_ratio {
      good_service_filter  = "metric.type=\"prometheus.googleapis.com/entroly_api_requests_total/counter\" AND resource.type=\"prometheus_target\" AND resource.label.namespace=\"entroly-production\" AND resource.label.cluster=\"${local.cluster_name}\" AND metric.label.status=\"200\""
      total_service_filter = "metric.type=\"prometheus.googleapis.com/entroly_api_requests_total/counter\" AND resource.type=\"prometheus_target\" AND resource.label.namespace=\"entroly-production\" AND resource.label.cluster=\"${local.cluster_name}\""
    }
  }
}
resource "google_monitoring_alert_policy" "burn" {
  for_each              = local.burn_windows
  display_name          = "Entroly 99.5% SLO: ${each.key} error-budget burn"
  combiner              = "OR"
  enabled               = var.launch_enabled
  notification_channels = concat(var.notification_channels, var.phone_notification_channels)
  conditions {
    display_name = "Both windows exceed ${each.value.burn}x burn"
    condition_prometheus_query_language {
      query               = <<-PROMQL
        (
          sum(rate(entroly_api_requests_total{${local.selector},status=~"5.."}[${each.value.long}]))
          / sum(rate(entroly_api_requests_total{${local.selector}}[${each.value.long}])) > ${format("%.4f", each.value.burn * 0.005)}
        ) and (
          sum(rate(entroly_api_requests_total{${local.selector},status=~"5.."}[${each.value.short}]))
          / sum(rate(entroly_api_requests_total{${local.selector}}[${each.value.short}])) > ${format("%.4f", each.value.burn * 0.005)}
        )
      PROMQL
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }
  documentation {
    mime_type = "text/markdown"
    content   = "Valid authenticated optimization requests are failing, including capacity rejections and worker deadlines. Check Argo CD and Rollouts health, replicas, CPU/memory and recent image promotion. Acknowledge the phone page and create a postmortem for every real incident. Runbook: https://github.com/${var.github_repository}/blob/main/deploy/hosted-api/OPERATIONS.md"
  }
  depends_on = [google_project_service.api]
}
resource "google_monitoring_alert_policy" "telemetry_missing" {
  display_name          = "Entroly API telemetry missing"
  combiner              = "OR"
  enabled               = var.launch_enabled
  notification_channels = concat(var.notification_channels, var.phone_notification_channels)
  conditions {
    display_name = "No application request counter scraped for 10 minutes"
    condition_prometheus_query_language {
      query               = "absent_over_time(entroly_api_requests_total{${local.selector}}[10m]) == 1"
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }
  depends_on = [google_project_service.api]
}
resource "google_monitoring_uptime_check_config" "public" {
  display_name = "Entroly public TLS and readiness"
  timeout      = "10s"
  period       = "60s"
  http_check {
    path         = "/readyz"
    port         = 443
    use_ssl      = true
    validate_ssl = true
  }
  monitored_resource {
    type = "uptime_url"
    labels = {
      project_id = var.project_id
      host       = var.domain
    }
  }
  depends_on = [google_project_service.api]
}
resource "google_monitoring_alert_policy" "public" {
  display_name          = "Entroly public endpoint unavailable"
  combiner              = "OR"
  enabled               = var.launch_enabled
  notification_channels = concat(var.notification_channels, var.phone_notification_channels)
  conditions {
    display_name = "Public check fails for 2 minutes in multiple locations"
    condition_threshold {
      filter          = "metric.type=\"monitoring.googleapis.com/uptime_check/check_passed\" AND resource.type=\"uptime_url\" AND metric.label.check_id=\"${google_monitoring_uptime_check_config.public.uptime_check_id}\""
      comparison      = "COMPARISON_GT"
      threshold_value = 1
      duration        = "120s"
      aggregations {
        alignment_period     = "60s"
        per_series_aligner   = "ALIGN_NEXT_OLDER"
        cross_series_reducer = "REDUCE_COUNT_FALSE"
      }
      trigger {
        count = 1
      }
    }
  }
}
resource "google_monitoring_slo" "latency" {
  service             = google_monitoring_custom_service.api.service_id
  slo_id              = "latency-under-2s"
  display_name        = "95% of valid optimization requests succeed within two seconds"
  goal                = 0.95
  rolling_period_days = 30
  request_based_sli {
    good_total_ratio {
      good_service_filter  = "metric.type=\"prometheus.googleapis.com/entroly_api_latency_good_total/counter\" AND resource.type=\"prometheus_target\" AND resource.label.namespace=\"entroly-production\" AND resource.label.cluster=\"${local.cluster_name}\""
      total_service_filter = "metric.type=\"prometheus.googleapis.com/entroly_api_requests_total/counter\" AND resource.type=\"prometheus_target\" AND resource.label.namespace=\"entroly-production\" AND resource.label.cluster=\"${local.cluster_name}\""
    }
  }
}
resource "google_monitoring_alert_policy" "latency" {
  display_name          = "Entroly latency objective breached"
  combiner              = "OR"
  enabled               = var.launch_enabled
  notification_channels = concat(var.notification_channels, var.phone_notification_channels)
  conditions {
    display_name = "Fewer than 95% succeed within two seconds; at least 20 requests"
    condition_prometheus_query_language {
      query               = <<-PROMQL
        (sum(rate(entroly_api_latency_good_total{${local.selector}}[5m]))
        / sum(rate(entroly_api_requests_total{${local.selector}}[5m])) < 0.95)
        and (sum(increase(entroly_api_requests_total{${local.selector}}[5m])) >= 20)
      PROMQL
      duration            = "300s"
      evaluation_interval = "60s"
    }
  }
  depends_on = [google_project_service.api]
}
resource "google_monitoring_alert_policy" "budget_exhausted" {
  display_name          = "Entroly rolling availability budget exhausted"
  combiner              = "OR"
  enabled               = var.launch_enabled
  notification_channels = var.notification_channels
  conditions {
    display_name = "30-day eligible request failure ratio exceeds 0.5%"
    condition_prometheus_query_language {
      query               = <<-PROMQL
        (sum(increase(entroly_api_requests_total{${local.selector},status=~"5.."}[30d]))
        / sum(increase(entroly_api_requests_total{${local.selector}}[30d])) > 0.005)
        and (sum(increase(entroly_api_requests_total{${local.selector}}[30d])) >= 20)
      PROMQL
      duration            = "300s"
      evaluation_interval = "60s"
    }
  }
  documentation {
    mime_type = "text/markdown"
    content   = "The rolling 30-day request error budget is exhausted. Freeze nonessential releases, review incidents and agree on recovery actions. Urgent burn and endpoint failures have separate phone-backed policies."
  }
  depends_on = [google_project_service.api]
}
