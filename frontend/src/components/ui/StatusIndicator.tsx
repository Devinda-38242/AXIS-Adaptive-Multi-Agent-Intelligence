
import type { HTMLAttributes } from "react";

export type StatusType =
  | "online"
  | "offline"
  | "active"
  | "idle"
  | "success"
  | "warning"
  | "error"
  | "pending";

interface StatusIndicatorProps
  extends HTMLAttributes<HTMLSpanElement> {
  status: StatusType;
  label?: string;
  showDot?: boolean;
}

export default function StatusIndicator({
  status,
  label,
  showDot = true,
  className = "",
  ...props
}: StatusIndicatorProps) {
  return (
    <span
      className={`axis-status axis-status--${status} ${className}`.trim()}
      {...props}
    >
      {showDot && <span className="axis-status__dot" aria-hidden="true" />}
      <span>{label ?? status}</span>
    </span>
  );
}
