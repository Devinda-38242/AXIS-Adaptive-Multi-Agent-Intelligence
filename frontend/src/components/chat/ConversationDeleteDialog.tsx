import { LoaderCircle } from "lucide-react";

interface ConversationDeleteDialogProps {
  title: string;
  isPending: boolean;
  error: string | null;
  canSubmit: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}

export default function ConversationDeleteDialog({
  title,
  isPending,
  error,
  canSubmit,
  onCancel,
  onConfirm,
}: ConversationDeleteDialogProps) {
  return (
    <div className="axis-chat-delete-backdrop">
      <section
        className="axis-chat-delete-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="axis-delete-conversation-title"
        aria-describedby="axis-delete-conversation-description"
      >
        <span className="axis-chat-delete-dialog__eyebrow">DELETE CONVERSATION</span>
        <h3 id="axis-delete-conversation-title">Delete this conversation?</h3>
        <p id="axis-delete-conversation-description">
          “{title}” and its messages will be permanently deleted.
        </p>
        {error && <p className="axis-chat__error" role="alert">{error}</p>}
        <div className="axis-chat-delete-dialog__actions">
          <button type="button" onClick={onCancel} disabled={isPending}>Cancel</button>
          <button type="button" className="is-danger" onClick={onConfirm} disabled={isPending || !canSubmit}>
            {isPending ? <><LoaderCircle size={15} className="axis-chat-delete-dialog__spinner"/> Deleting…</> : "Delete conversation"}
          </button>
        </div>
      </section>
    </div>
  );
}
