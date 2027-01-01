export interface AuthUser {
  id: string;
  email: string;
  full_name: string;
  created_at: string;
}

export interface RegisterPayload {
  full_name: string;
  email: string;
  password: string;
}

export interface LoginPayload {
  email: string;
  password: string;
}

export interface ConversationSummary {
  id: string;
  session_id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationHistory {
  session_id: string;
  messages: Array<{
    id: string;
    role: "user" | "assistant" | "system";
    content: string;
    created_at: string;
  }>;
}
