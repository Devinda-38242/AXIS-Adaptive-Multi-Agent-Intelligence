export interface ChatRequest {
  message: string;
  session_id?: string;
  dataset_id?: string;
}

export interface ChatResponse {
  response: string;
  model: string;
  status: string;
  session_id: string;
  user_id: string;
  workflow_id: string | null;
  thread_id: string | null;
  workflow_status: string | null;
}
