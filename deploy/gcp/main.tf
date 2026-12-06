locals {
  cluster_name = "entroly-production"
  services = toset([
    "container.googleapis.com", "compute.googleapis.com", "artifactregistry.googleapis.com",
    "monitoring.googleapis.com", "logging.googleapis.com", "iam.googleapis.com",
    "iamcredentials.googleapis.com", "sts.googleapis.com", "billingbudgets.googleapis.com",
    "secretmanager.googleapis.com", "cloudtrace.googleapis.com"
  ])
}
resource "google_project_service" "api" {
  for_each           = local.services
  service            = each.key
  disable_on_destroy = false
}
resource "google_compute_network" "main" {
  name                    = "entroly"
  auto_create_subnetworks = false
  depends_on              = [google_project_service.api]
}
resource "google_compute_subnetwork" "main" {
  name                     = "entroly"
  ip_cidr_range            = "10.40.0.0/20"
  network                  = google_compute_network.main.id
  private_ip_google_access = true
  secondary_ip_range {
    range_name    = "pods"
    ip_cidr_range = "10.44.0.0/16"
  }
  secondary_ip_range {
    range_name    = "services"
    ip_cidr_range = "10.48.0.0/20"
  }
}
resource "google_service_account" "nodes" {
  account_id   = "entroly-nodes"
  display_name = "Entroly GKE nodes"
  depends_on   = [google_project_service.api]
}
resource "google_project_iam_member" "nodes" {
  for_each = toset([
    "roles/container.defaultNodeServiceAccount", "roles/artifactregistry.reader",
    "roles/monitoring.metricWriter"
  ])
  project = var.project_id
  role    = each.key
  member  = "serviceAccount:${google_service_account.nodes.email}"
}
resource "google_container_cluster" "main" {
  name                = local.cluster_name
  location            = var.region
  enable_autopilot    = true
  deletion_protection = true
  network             = google_compute_network.main.id
  subnetwork          = google_compute_subnetwork.main.id
  release_channel {
    channel = "REGULAR"
  }
  cluster_autoscaling {
    auto_provisioning_defaults {
      service_account = google_service_account.nodes.email
      oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
    }
  }
  ip_allocation_policy {
    cluster_secondary_range_name  = "pods"
    services_secondary_range_name = "services"
  }
  master_authorized_networks_config {
    cidr_blocks {
      cidr_block   = var.admin_cidr
      display_name = "operator"
    }
  }
  monitoring_config {
    enable_components = ["SYSTEM_COMPONENTS"]
    managed_prometheus {
      enabled = true
    }
  }
  logging_config {
    enable_components = ["SYSTEM_COMPONENTS", "WORKLOADS"]
  }
  depends_on = [google_project_iam_member.nodes]
}
resource "google_artifact_registry_repository" "images" {
  location      = var.region
  repository_id = "entroly"
  format        = "DOCKER"
  depends_on    = [google_project_service.api]
}
resource "google_compute_global_address" "api" {
  name       = "entroly-api"
  depends_on = [google_project_service.api]
}
resource "google_billing_budget" "main" {
  count           = var.billing_account == "" ? 0 : 1
  billing_account = var.billing_account
  display_name    = "Entroly monthly budget (notification only)"
  budget_filter {
    projects = ["projects/${data.google_project.main.number}"]
  }
  amount {
    specified_amount {
      currency_code = "USD"
      units         = tostring(var.monthly_budget_usd)
    }
  }
  threshold_rules {
    threshold_percent = 0.5
  }
  threshold_rules {
    threshold_percent = 0.9
  }
  threshold_rules {
    threshold_percent = 1.0
  }
  depends_on = [google_project_service.api]
}
data "google_project" "main" {}

output "cluster_credentials_command" {
  value = "gcloud container clusters get-credentials ${google_container_cluster.main.name} --region ${var.region} --project ${var.project_id}"
}
output "api_ip" {
  value = google_compute_global_address.api.address
}
output "image_repository" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}/hosted-api"
}
