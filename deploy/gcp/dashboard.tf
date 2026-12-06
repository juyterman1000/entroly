resource "google_monitoring_dashboard" "api" {
  dashboard_json = jsonencode({
    displayName = "Entroly production API"
    gridLayout = {
      columns = 2
      widgets = [for chart in [
        { title = "Request availability (rolling 30 days)", query = "1 - sum(increase(entroly_api_requests_total{${local.selector},status=~\"5..\"}[30d])) / sum(increase(entroly_api_requests_total{${local.selector}}[30d]))" },
        { title = "Valid requests per second", query = "sum(rate(entroly_api_requests_total{${local.selector}}[5m]))" },
        { title = "P95 processing latency in seconds", query = "histogram_quantile(0.95, sum by (le) (rate(entroly_api_duration_seconds_bucket{${local.selector}}[5m])))" },
        { title = "Failed requests per second", query = "sum by (status) (rate(entroly_api_requests_total{${local.selector},status=~\"5..\"}[5m]))" }
        ] : {
        title = chart.title
        xyChart = {
          dataSets = [{ timeSeriesQuery = { prometheusQuery = chart.query }, plotType = "LINE" }]
          yAxis    = { scale = "LINEAR" }
        }
      }]
    }
  })
  depends_on = [google_project_service.api]
}
