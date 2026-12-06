data "google_client_config" "operator" {}
provider "helm" {
  kubernetes = {
    host                   = "https://${google_container_cluster.main.endpoint}"
    token                  = data.google_client_config.operator.access_token
    cluster_ca_certificate = base64decode(google_container_cluster.main.master_auth[0].cluster_ca_certificate)
  }
}
resource "helm_release" "argocd" {
  name             = "argocd"
  repository       = "https://argoproj.github.io/argo-helm"
  chart            = "argo-cd"
  version          = "10.20.4"
  namespace        = "argocd"
  create_namespace = true
  atomic           = true
  timeout          = 900
  values           = [file("${path.module}/argocd-values.yaml")]
}
resource "google_service_account" "secret_reader" {
  account_id = "entroly-secrets"
  depends_on = [google_project_service.api]
}
resource "google_service_account_iam_member" "secret_reader" {
  service_account_id = google_service_account.secret_reader.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "serviceAccount:${var.project_id}.svc.id.goog[entroly-production/entroly-secret-reader]"
}
resource "google_secret_manager_secret" "api" {
  for_each  = toset(["entroly-api-key-hashes", "entroly-api-smoke-key"])
  secret_id = each.key
  replication {
    auto {}
  }
  depends_on = [google_project_service.api]
  lifecycle {
    prevent_destroy = true
  }
}
resource "google_secret_manager_secret_iam_member" "reader" {
  for_each  = google_secret_manager_secret.api
  secret_id = each.value.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.secret_reader.email}"
}
resource "google_service_account" "telemetry" {
  account_id = "entroly-telemetry"
  depends_on = [google_project_service.api]
}
resource "google_service_account_iam_member" "telemetry" {
  service_account_id = google_service_account.telemetry.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "serviceAccount:${var.project_id}.svc.id.goog[observability/otel-collector]"
}
resource "google_project_iam_member" "telemetry" {
  for_each = toset(["roles/monitoring.metricWriter", "roles/cloudtrace.agent", "roles/logging.logWriter"])
  project  = var.project_id
  role     = each.key
  member   = "serviceAccount:${google_service_account.telemetry.email}"
}
