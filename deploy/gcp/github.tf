resource "google_service_account" "publisher" {
  account_id   = "entroly-image-publisher"
  display_name = "GitHub image builds; no Kubernetes deployment permission"
  depends_on   = [google_project_service.api]
}
resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "entroly-github"
  depends_on                = [google_project_service.api]
}
resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github"
  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
    "attribute.ref"        = "assertion.ref"
  }
  attribute_condition = "assertion.repository == '${var.github_repository}' && assertion.ref == 'refs/heads/main'"
  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}
resource "google_service_account_iam_member" "github" {
  service_account_id = google_service_account.publisher.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository/${var.github_repository}"
}
resource "google_artifact_registry_repository_iam_member" "publisher" {
  location   = google_artifact_registry_repository.images.location
  repository = google_artifact_registry_repository.images.name
  role       = "roles/artifactregistry.writer"
  member     = "serviceAccount:${google_service_account.publisher.email}"
}
output "github_wif_provider" {
  value = google_iam_workload_identity_pool_provider.github.name
}
output "github_publisher_service_account" {
  value = google_service_account.publisher.email
}
