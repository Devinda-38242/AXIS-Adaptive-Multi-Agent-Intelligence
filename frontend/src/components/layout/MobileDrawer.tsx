import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import { useEffect } from "react";

import type { BackendHealth } from "../../api/health";
import Sidebar from "./Sidebar";

interface MobileDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  health: BackendHealth;
}

export default function MobileDrawer({
  isOpen,
  onClose,
  health,
}: MobileDrawerProps) {
  useEffect(() => {
    if (!isOpen) {
      return;
    }

    function handleEscape(event: KeyboardEvent) {
      if (event.key === "Escape") {
        onClose();
      }
    }

    window.addEventListener("keydown", handleEscape);
    return () => window.removeEventListener("keydown", handleEscape);
  }, [isOpen, onClose]);

  return (
    <AnimatePresence>
      {isOpen && (
        <div className="axis-mobile-drawer">
          <motion.button
            type="button"
            className="axis-mobile-drawer__backdrop"
            aria-label="Close navigation"
            onClick={onClose}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          />

          <motion.aside
            className="axis-mobile-drawer__panel"
            role="dialog"
            aria-modal="true"
            aria-label="Main navigation"
            initial={{ x: "-100%" }}
            animate={{ x: 0 }}
            exit={{ x: "-100%" }}
            transition={{ duration: 0.25, ease: "easeInOut" }}
          >
            <button
              autoFocus
              type="button"
              className="axis-mobile-drawer__close"
              onClick={onClose}
              aria-label="Close navigation"
            >
              <X size={19} />
            </button>

            <Sidebar
              collapsed={false}
              health={health}
              onToggle={onClose}
              onNavigate={onClose}
            />
          </motion.aside>
        </div>
      )}
    </AnimatePresence>
  );
}