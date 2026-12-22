import { CalendarDays, Plus } from "lucide-react";
import {
  matchingSessions,
  sessionKinds,
  type Activity,
  type RaceEvent,
} from "./model";

export function Welcome({ create }: { create: () => void }) {
  return (
    <div className="actWelcome">
      <div>
        <CalendarDays size={30} />
        <h1>Start your first session</h1>
        <p>
          One practice or race day is a session. Add a run each time you drive.
          You can link recordings later.
        </p>
        <button className="cta" onClick={create}>
          <Plus size={18} /> New session
        </button>
      </div>
      <svg viewBox="0 0 460 300" aria-hidden="true">
        <defs>
          <path
            id="circuit"
            d="M95 245 H350 Q410 245 410 185 V95 Q410 50 365 50 H330 Q280 50 280 100 V125 C280 185 200 185 200 125 V105 Q200 55 150 55 H100 Q50 55 50 105 V200 Q50 245 95 245 Z"
          />
        </defs>
        <g fill="none">
          <use href="#circuit" stroke="var(--line)" strokeWidth="54" />
          <use href="#circuit" stroke="var(--inset)" strokeWidth="51" />
          <use
            href="#circuit"
            stroke="var(--border-strong)"
            strokeDasharray="4 6"
            strokeWidth="2"
          />
          <path
            d="M105 227 C225 227 262 262 342 249 S390 190 415 109 S269 42 291 105 S188 211 186 121 S95 68 71 93 S0 227 105 227"
            stroke="var(--grid-mark)"
            strokeWidth="3"
          />
        </g>
        <path d="M146 217 l25 11 -26 9 5 -10Z" fill="var(--grid-mark)" />
        <path
          d="M214 220v50 M224 220v50"
          stroke="var(--text)"
          strokeWidth="5"
          strokeDasharray="5 5"
        />
        <path
          d="M219 225v45"
          stroke="var(--text)"
          strokeWidth="5"
          strokeDasharray="5 5"
        />
      </svg>
    </div>
  );
}

type Props = {
  items: Activity[];
  events: Map<string, RaceEvent>;
  session: Activity;
  creating: boolean;
  locked: boolean;
  query: string;
  search: (value: string) => void;
  select: (id: string) => void;
  create: () => void;
};

export function SessionRail({
  items,
  events,
  session,
  creating,
  locked,
  query,
  search,
  select,
  create,
}: Props) {
  const active = creating ? undefined : session.id;
  const visible = matchingSessions(items, events, query);
  return (
    <div className="actRail sessionRail">
      <select
        className="actCompact"
        aria-label="Choose a session"
        disabled={locked}
        value={session.id}
        onChange={(e) => select(e.target.value)}
      >
        {items.map((item) => (
          <option key={item.id} value={item.id} translate="no">
            {item.name} · {item.date}
          </option>
        ))}
      </select>
      <button className="cta" disabled={locked} onClick={create}>
        <Plus size={16} />
        New session
      </button>
      {items.length > 1 && (
        <input
          type="search"
          placeholder="Find a session or track"
          aria-label="Find a session or track"
          value={query}
          onChange={(e) => search(e.target.value)}
        />
      )}
      {!visible.length && <small>No matching sessions</small>}
      {visible.map((s) => (
        <button
          key={s.id}
          disabled={locked}
          className="actPick"
          aria-pressed={s.id === active}
          onClick={() => select(s.id)}
        >
          <strong translate="no">{s.name}</strong>
          <small>
            <time>{s.date}</time> · <span>{sessionKinds[s.kind]}</span>
          </small>
          {s.track_name && <small translate="no">{s.track_name}</small>}
        </button>
      ))}
    </div>
  );
}
