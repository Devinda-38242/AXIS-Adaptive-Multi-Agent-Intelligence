import { AuthProvider } from "./auth/AuthProvider";
import { useBackendHealth } from "./hooks/useBackendHealth";
import AppRoutes from "./routes/AppRoutes";

export default function App() {
  const { health } = useBackendHealth();
  return <AuthProvider><AppRoutes health={health}/></AuthProvider>;
}
