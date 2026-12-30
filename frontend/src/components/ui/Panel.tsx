
import type { HTMLAttributes, ReactNode } from "react";

interface PanelProps extends HTMLAttributes<HTMLElement> {
  title?: string;
  description?: string;
  action?: ReactNode;
  children: ReactNode;
}

export default function Panel({
  title,
  description,
  action,
  children,
  className = "",
  ...props
}: PanelProps) {
  return (
    <section
      className={`axis-panel ${className}`.trim()}
      {...props}
    >
      {(title || description || action) && (
        <header className="axis-panel__header">
          <div className="axis-panel__heading">
            {title && <h2>{title}</h2>}
            {description && <p>{description}</p>}
          </div>

          {action && (
            <div className="axis-panel__action">
              {action}
            </div>
          )}
        </header>
      )}

      <div className="axis-panel__content">
        {children}
      </div>
    </section>
  );
}
