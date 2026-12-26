variable "project_id" {
  description = "GCP Project ID where all resources are provisioned."
  type        = string
}

variable "region" {
  description = "Primary GCP region for Cloud Run, Artifact Registry, and Scheduler."
  type        = string
  default     = "us-central1"
}

variable "gcs_bucket_name" {
  description = "Globally unique GCS bucket name for ML models and raw/processed artifacts."
  type        = string
}

variable "bq_dataset_id" {
  description = "BigQuery dataset ID storing retail analytics and ML predictions."
  type        = string
  default     = "retail_data"
}

variable "artifact_registry_repo" {
  description = "Artifact Registry Docker repository name."
  type        = string
  default     = "ecommerce-ml-pipeline"
}

variable "image_tag" {
  description = "Container image tag deployed to Cloud Run services and jobs."
  type        = string
  default     = "latest"
}

variable "database_url" {
  description = "PostgreSQL/Neon connection string (kept out of version control)."
  type        = string
  sensitive   = true
}
