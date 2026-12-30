import { motion } from "framer-motion";
import { ArrowDownRight, Layers3 } from "lucide-react";

import StatusIndicator from "../components/ui/StatusIndicator";

interface ModulePlaceholderProps {
  title: string;
  description: string;
  moduleNumber: string;
}

export default function ModulePlaceholder({
  title,
  description,
  moduleNumber,
}: ModulePlaceholderProps) {
  return (
    <motion.section
      className="axis-module-placeholder"
      initial={{ opacity: 0, y: 9 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      aria-labelledby="axis-module-title"
    >
      <header className="axis-module-placeholder__heading">
        <span className="axis-module-placeholder__icon">
          <Layers3 size={21} strokeWidth={1.5} aria-hidden="true" />
        </span>
        <div>
          <span className="axis-module-placeholder__eyebrow">
            AXIS INTELLIGENCE / MODULE {moduleNumber}
          </span>
          <h1 id="axis-module-title">{title}</h1>
          <p>{description}</p>
        </div>
      </header>

      <div className="axis-module-placeholder__grid">
        <article className="axis-module-placeholder__card">
          <span>Module surface</span>
          <strong>{title}</strong>
          <p>
            This route is preserved in the AXIS workspace and uses the shared
            command-centre design system.
          </p>
        </article>
        <article className="axis-module-placeholder__card">
          <span>Data contract</span>
          <strong>Not connected</strong>
          <p>
            No dedicated {title.toLowerCase()} data endpoint is exposed by the
            current backend.
          </p>
        </article>
        <article className="axis-module-placeholder__card">
          <span>Platform signal</span>
          <strong>Awaiting API capability</strong>
          <p>
            Live records and controls will appear when the backend provides
            this module's data contract.
          </p>
        </article>
      </div>

      <div className="axis-module-placeholder__status">
        <StatusIndicator status="idle" label="Operational data unavailable" />
        <span className="axis-module-placeholder__route-note">
          <ArrowDownRight size={13} aria-hidden="true" />
          No simulated data
        </span>
      </div>
    </motion.section>
  );
}
