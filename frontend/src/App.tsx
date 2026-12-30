import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { useQuery } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import InitializationScreen from "./components/branding/InitializationScreen";
import { fetchBackendHealth } from "./api/health";
import AppRoutes from "./routes/AppRoutes";

export default function App() {
  const [hasEntered, setHasEntered] = useState(false);
  const entryStarted = useRef(false);
  const reduceMotion = useReducedMotion() ?? false;
  const navigate = useNavigate();
  const healthQuery = useQuery({
    queryKey: ["backend-health"],
    queryFn: fetchBackendHealth,
    staleTime: 30_000,
    refetchInterval: 60_000,
    refetchOnWindowFocus: true,
    retry: false,
  });

  const health =
    healthQuery.data ?? {
      status: "unavailable" as const,
      checkedAt: new Date().toISOString(),
    };

  function enterApplication() {
    if (entryStarted.current) {
      return;
    }

    entryStarted.current = true;
    navigate("/", { replace: true });
    setHasEntered(true);
  }

  return (
    <AnimatePresence mode="wait" initial={false}>
      {hasEntered ? (
        <motion.div
          key="application"
          initial={{ opacity: 0, y: reduceMotion ? 0 : 7 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: reduceMotion ? 0 : 0.32, ease: "easeOut" }}
        >
          <AppRoutes health={health} />
        </motion.div>
      ) : (
        <InitializationScreen
          key="welcome"
          onEnter={enterApplication}
          reduceMotion={reduceMotion}
        />
      )}
    </AnimatePresence>
  );
}