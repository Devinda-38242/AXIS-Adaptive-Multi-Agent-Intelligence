import { Activity, ArrowRight, ArrowUpRight, ShieldCheck } from "lucide-react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import type { BackendHealth } from "../api/health";
import "./auth.css";

export function EntryPage({ health }: { health: BackendHealth }) {
  return (
    <main className="axis-entry">
      <div className="axis-auth-atmosphere" aria-hidden="true">
        <svg viewBox="0 0 1440 900" preserveAspectRatio="none">
          <path d="M-120 690 C170 480 340 830 630 630 S1110 445 1570 680" />
          <path d="M-130 735 C180 525 370 875 670 675 S1140 490 1570 725" />
          <path d="M740 -130 C900 50 1100 35 1240 190 S1430 240 1590 125" />
          <path d="M-90 245 C180 80 360 390 650 205 S1120 50 1540 260" />
        </svg>
      </div>
      <header className="axis-entry__top"><Brand lockup="full"/><span className={`axis-entry__connection is-${health.state}`}><i/><Activity size={14}/>{health.state === "connected" ? "API connected" : health.state === "checking" ? "Checking API" : "API unavailable"}</span></header>
      <motion.section className="axis-entry__main" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .45 }}>
        <div className="axis-entry__intro"><span className="axis-entry__eyebrow">ADAPTIVE MULTI-AGENT INTELLIGENCE</span><h1>Intelligence,<br/><em>orchestrated.</em></h1><p>Bring data, specialist agents and adaptive workflows together in one intelligence workspace built to turn complex questions into clear direction.</p><div className="axis-entry__assurance"><ShieldCheck size={16}/><span>Private workspace. Your conversations stay scoped to your account.</span></div></div>
        <div className="axis-entry__actions"><span className="axis-entry__action-kicker">YOUR WORKSPACE IS AWAITING</span><h2>Make your next question count.</h2><p>Sign in to continue your work, or create an account to begin with AXIS.</p><Link className="axis-auth-button axis-auth-button--primary" to="/login">Sign In <ArrowRight size={17}/></Link><Link className="axis-auth-button axis-auth-button--secondary" to="/register">Create Account <ArrowUpRight size={16}/></Link><small>Secure email and password access</small></div>
      </motion.section>
      <footer className="axis-entry__footer"><span>AXIS · ADAPTIVE MULTI-AGENT INTELLIGENCE</span><span>BUILT FOR COMPLEX WORK</span></footer>
    </main>
  );
}

export function Brand({ lockup = "full", large = false }: { lockup?: "full" | "icon"; large?: boolean }) {
  return <div className={`axis-brand ${large ? "axis-brand--large" : ""}`}><img src="/branding/axis-icon.png" alt=""/><div><span>AXIS</span>{lockup === "full" && <small>ADAPTIVE MULTI-AGENT INTELLIGENCE</small>}</div></div>;
}
