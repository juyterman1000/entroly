terraform {
  required_version = ">= 1.7, < 2"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.0"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 3.0"
    }
  }
  # Configure an encrypted, access-controlled GCS backend before production apply.
}
provider "google" {
  project = var.project_id
  region  = var.region
}
