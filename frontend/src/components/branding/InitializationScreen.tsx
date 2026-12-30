import { motion } from "framer-motion";
import { ArrowRight } from "lucide-react";
import { useRef, useState } from "react";

import Button from "../ui/Button";
import "./initialization.css";

interface InitializationScreenProps {
  onEnter: () => void;
  reduceMotion: boolean;
}

export default function InitializationScreen({
  onEnter,
  reduceMotion,
}: InitializationScreenProps) {
  const [transitioning, setTransitioning] = useState(false);
  const activationStarted = useRef(false);

  function handleEnter() {
    if (activationStarted.current) {
      return;
    }

    activationStarted.current = true;
    setTransitioning(true);
    onEnter();
  }

  return (
    <motion.main
      className="axis-initialization"
      initial={{ opacity: reduceMotion ? 1 : 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: reduceMotion ? 0 : 0.34, ease: "easeOut" }}
      aria-labelledby="axis-welcome-title"
    >
      <div className="axis-initialization__ambient" aria-hidden="true">
        <svg viewBox="0 0 1600 1000" preserveAspectRatio="none">
          <g className="axis-initialization__network">
            <path d="M80 210 360 325 620 205 900 390 1190 245 1515 355" />
            <path d="M120 790 405 650 650 805 930 620 1210 770 1510 610" />
            <path d="M235 100 430 290 280 500 520 690 390 915" />
            <path d="M1370 70 1195 270 1380 470 1160 685 1350 915" />
          </g>
          <g className="axis-initialization__contours">
            <circle cx="800" cy="500" r="178" />
            <circle cx="800" cy="500" r="255" />
            <circle cx="800" cy="500" r="335" />
          </g>
          <g className="axis-initialization__trails">
            <path
              className="axis-initialization__trail"
              d="M-160 735 C150 560 360 900 725 735 S1280 565 1760 760"
            />
            <path
              className="axis-initialization__trail axis-initialization__trail--pulse"
              d="M-160 735 C150 560 360 900 725 735 S1280 565 1760 760"
            />
            <path
              className="axis-initialization__trail axis-initialization__trail--second"
              d="M-190 815 C190 645 390 965 770 825 S1280 680 1780 830"
            />
            <path
              className="axis-initialization__trail axis-initialization__trail--second axis-initialization__trail--pulse"
              d="M-190 815 C190 645 390 965 770 825 S1280 680 1780 830"
            />
            <path
              className="axis-initialization__trail axis-initialization__trail--upper"
              d="M-160 300 C190 130 460 430 820 280 S1350 155 1770 350"
            />
            <path
              className="axis-initialization__trail axis-initialization__trail--upper axis-initialization__trail--pulse"
              d="M-160 300 C190 130 460 430 820 280 S1350 155 1770 350"
            />
            <path
              className="axis-initialization__trail axis-initialization__trail--diagonal"
              d="M720 -150 C850 95 1090 5 1250 190 S1460 265 1760 90"
            />
            <path
              className="axis-initialization__trail axis-initialization__trail--diagonal axis-initialization__trail--pulse"
              d="M720 -150 C850 95 1090 5 1250 190 S1460 265 1760 90"
            />
          </g>
          <g className="axis-initialization__particles">
            <circle cx="182" cy="370" r="2.2" />
            <circle cx="345" cy="540" r="1.7" />
            <circle cx="570" cy="160" r="2" />
            <circle cx="1040" cy="180" r="1.8" />
            <circle cx="1275" cy="515" r="2.2" />
            <circle cx="1115" cy="860" r="1.7" />
            <circle cx="430" cy="875" r="1.9" />
          </g>
        </svg>
      </div>

      <motion.section
        className="axis-initialization__content"
        initial={{ opacity: reduceMotion ? 1 : 0, y: reduceMotion ? 0 : 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: reduceMotion ? 0 : 0.45, ease: "easeOut" }}
      >
        <div className="axis-initialization__brand">
          <span className="axis-initialization__emblem">
            <img src="/branding/axis-icon.png" alt="AXIS" />
          </span>
        </div>

        <div className="axis-initialization__identity">
          <span className="axis-initialization__eyebrow">AXIS INTELLIGENCE</span>
          <h1 id="axis-welcome-title">Adaptive Multi-Agent Intelligence</h1>
          <p>
            Bring data, specialist agents and adaptive workflows together to
            uncover clear, actionable business insight.
          </p>
        </div>

        <Button
          className="axis-initialization__enter"
          icon={<ArrowRight size={17} aria-hidden="true" />}
          disabled={transitioning}
          onClick={handleEnter}
        >
          Enter AXIS Intelligence
        </Button>

        <span className="axis-initialization__version">Version 0.0.0</span>
      </motion.section>
    </motion.main>
  );
}
