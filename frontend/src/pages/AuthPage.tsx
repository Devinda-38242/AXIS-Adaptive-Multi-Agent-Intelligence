import { AnimatePresence, motion } from "framer-motion";
import { ArrowLeft, ArrowRight, Eye, EyeOff, LoaderCircle, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../auth/authContext";
import { Brand } from "./EntryPage";
import "./auth.css";

type AuthMode = "login" | "register";

export default function AuthPage({ mode }: { mode: AuthMode }) {
  const auth = useAuth();
  const location = useLocation();
  const navigate = useNavigate();
  const destination = (location.state as { from?: { pathname?: string } } | null)?.from?.pathname ?? "/dashboard";
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [acknowledged, setAcknowledged] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState("");
  const registering = mode === "register";

  useEffect(() => {
    if (auth.status === "authenticated") navigate(destination, { replace: true });
  }, [auth.status, destination, navigate]);

  if (auth.status === "authenticated") return <Navigate to={destination} replace/>;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setFormError("");
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setFormError("Enter a valid email address.");
      return;
    }
    if (password.length > 256 || (registering && password.length < 12)) {
      setFormError(registering ? "Use a password between 12 and 256 characters." : "Your password is too long.");
      return;
    }
    if (registering && password !== confirmPassword) {
      setFormError("Your passwords do not match.");
      return;
    }
    if (registering && !acknowledged) {
      setFormError("Please acknowledge how AXIS scopes account data.");
      return;
    }
    setSubmitting(true);
    try {
      const credentials = { email: email.trim().toLowerCase(), password };
      if (registering) await auth.signUp({ ...credentials, full_name: name.trim() });
      else await auth.signIn(credentials);
    } catch (error) {
      setFormError(error instanceof Error ? error.message : "Authentication could not be completed.");
    } finally {
      setSubmitting(false);
    }
  }

  return <main className="axis-auth-page">
    <div className="axis-auth-atmosphere" aria-hidden="true"><svg viewBox="0 0 1440 900" preserveAspectRatio="none"><path d="M-120 690 C170 480 340 830 630 630 S1110 445 1570 680"/><path d="M-130 735 C180 525 370 875 670 675 S1140 490 1570 725"/><path d="M740 -130 C900 50 1100 35 1240 190 S1430 240 1590 125"/><path d="M-90 245 C180 80 360 390 650 205 S1120 50 1540 260"/></svg></div>
    <Link className="axis-auth-back" to="/" aria-label="Back to AXIS entry"><ArrowLeft size={16}/> Back to AXIS</Link>
    <section className="axis-auth-frame" aria-label={registering ? "Create an AXIS account" : "Sign in to AXIS"}>
      <motion.aside className="axis-auth-brand-panel" initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: .4 }}>
        <Brand large/>
        <div className="axis-auth-brand-copy"><span className="axis-auth-eyebrow">YOUR INTELLIGENCE WORKSPACE</span><h1>{registering ? <>Build your<br/><em>intelligence workspace.</em></> : <>Welcome<br/><em>back.</em></>}</h1><p>{registering ? "Create your account and experience adaptive multi-agent intelligence." : "Your intelligence workspace is ready."}</p></div>
        <div className="axis-auth-brand-foot"><span className="axis-auth-brand-orbit" aria-hidden="true"><i/><i/><i/></span><span>ONE PLATFORM.<br/>SPECIALIST INTELLIGENCE.</span></div>
      </motion.aside>
      <motion.section className="axis-auth-form-panel" initial={{ opacity: 0, x: 8 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: .4, delay: .05 }}>
        <div className="axis-auth-mobile-brand"><Brand/></div>
        <div className="axis-auth-form-heading"><span className="axis-auth-eyebrow">ACCOUNT ACCESS</span><h2>{registering ? "Create your account" : "Sign in"}</h2><p>{registering ? "Set up your private AXIS workspace." : "Enter your credentials to continue."}</p></div>
        <form className="axis-auth-form" onSubmit={submit} noValidate>
          {registering && <label>Full name<input autoComplete="name" value={name} onChange={(event) => setName(event.target.value)} required maxLength={120} placeholder="Your name"/></label>}
          <label>Email address<input type="email" autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} required maxLength={320} placeholder="you@example.com"/></label>
          <label>Password<div className="axis-auth-password"><input type={showPassword ? "text" : "password"} autoComplete={registering ? "new-password" : "current-password"} value={password} onChange={(event) => setPassword(event.target.value)} required minLength={registering ? 12 : 1} maxLength={256} placeholder={registering ? "At least 12 characters" : "Your password"}/><button type="button" onClick={() => setShowPassword((shown) => !shown)} aria-label={showPassword ? "Hide password" : "Show password"}>{showPassword ? <EyeOff size={17}/> : <Eye size={17}/>}</button></div></label>
          {registering && <><p className="axis-auth-hint">Use at least 12 characters. A longer phrase is easier to remember and harder to guess.</p><label>Confirm password<div className="axis-auth-password"><input type={showConfirm ? "text" : "password"} autoComplete="new-password" value={confirmPassword} onChange={(event) => setConfirmPassword(event.target.value)} required minLength={12} maxLength={256} placeholder="Enter your password again"/><button type="button" onClick={() => setShowConfirm((shown) => !shown)} aria-label={showConfirm ? "Hide confirmation password" : "Show confirmation password"}>{showConfirm ? <EyeOff size={17}/> : <Eye size={17}/>}</button></div></label><label className="axis-auth-ack"><input type="checkbox" checked={acknowledged} onChange={(event) => setAcknowledged(event.target.checked)}/><span>I acknowledge AXIS stores my account and conversation data in this workspace.</span></label></>}
          <AnimatePresence>{formError && <motion.p className="axis-auth-error" role="alert" initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>{formError}</motion.p>}</AnimatePresence>
          {auth.status === "error" && !auth.csrfToken && <div className="axis-auth-error" role="alert">{auth.error ?? "Secure account access is unavailable."}<button type="button" onClick={() => void auth.restore()}>Retry connection</button></div>}
          <button className="axis-auth-submit" type="submit" disabled={submitting || !auth.csrfToken || !email.trim() || !password || (registering && (!name.trim() || password.length < 12 || !confirmPassword || !acknowledged))}>{submitting ? <><LoaderCircle className="axis-auth-spinner" size={17}/> {registering ? "Creating account…" : "Signing in…"}</> : <>{registering ? "Create Account" : "Sign In"} <ArrowRight size={17}/></>}</button>
        </form>
        <p className="axis-auth-switch">{registering ? "Already have an account?" : "New to AXIS?"} <Link to={registering ? "/login" : "/register"}>{registering ? "Sign In" : "Create Account"}</Link></p>
        <div className="axis-auth-security"><ShieldCheck size={15}/><span>Secure, private account access</span></div>
      </motion.section>
    </section>
    <footer className="axis-auth-footer">AXIS · ADAPTIVE MULTI-AGENT INTELLIGENCE</footer>
  </main>;
}
