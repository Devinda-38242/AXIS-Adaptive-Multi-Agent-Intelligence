export type WorkflowStatus = "PENDING" | "RUNNING" | "RETRYING" | "INTERRUPTED" | "COMPLETED" | "FAILED";

export interface WorkflowSummary {
  workflow_id: string;
  thread_id: string;
  status: WorkflowStatus;
  execution_type?: string | null;
  current_stage: string | null;
  failed_node: string | null;
  retry_count: number;
  max_retries: number;
  recovery_attempts: number;
  resumable: boolean;
  last_error_type: string | null;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  completed_at: string | null;
  duration_ms: number | null;
}

export interface WorkflowListResponse {
  items: WorkflowSummary[];
  total: number;
  offset: number;
  limit: number;
  status_counts: Array<{ status: WorkflowStatus; count: number }>;
}

export interface WorkflowStatusResponse {
  workflow_id: string;
  thread_id: string;
  user_id: string;
  status: WorkflowStatus;
  current_stage: string | null;
  failed_node: string | null;
  retry_count: number;
  max_retries: number;
  recovery_attempts: number;
  resumable: boolean;
  last_error_type: string | null;
  updated_at: string;
  completed_at: string | null;
  duration_ms: number | null;
}

export interface WorkflowDetailResponse extends WorkflowStatusResponse {
  session_id: string | null;
  conversation_id: string | null;
  last_error: string | null;
  execution_history: Array<Record<string, unknown>>;
  user_message_persisted: boolean;
  assistant_message_persisted: boolean;
  memory_extracted: boolean;
  created_at: string;
  started_at: string | null;
}

export interface WorkflowResumeResponse {
  workflow_id: string;
  thread_id: string;
  user_id: string;
  status: WorkflowStatus;
  current_stage: string | null;
  recovery_attempts: number;
  response: string | null;
  message: string;
}
