
import type { HTMLAttributes, ReactNode } from "react";

interface CardProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
  padding?: "none" | "small" | "medium" | "large";
}

export default function Card({
  children,
  padding = "medium",
  className = "",
  ...props
}: CardProps) {
  return (
    <div
      className={`axis-card axis-card--${padding} ${className}`.trim()}
      {...props}
    >
      {children}
    </div>
  );
}
