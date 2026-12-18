import type { Clip, Meta } from "./model";
export function Thumb({ clip }: { clip: Clip }) {
  return clip.sample !== undefined ? (
    <div
      className="picture sample"
      style={{
        backgroundPosition: ["0% 34%", "50% 29%", "100% 25%"][clip.sample],
      }}
    />
  ) : (
    <img className="picture" alt="" src={clip.image} />
  );
}

export function ReviewTable({
  clips,
  setClips,
  edit,
  issues,
}: {
  clips: Clip[];
  setClips: (clips: Clip[]) => void;
  edit: (i: number, p: Partial<Clip>) => void;
  issues: Map<string, string>;
}) {
  return (
    <div className="table">
      <div className="clip header">
        <input
          type="checkbox"
          aria-label="Select all"
          checked={clips.every((c) => c.selected)}
          onChange={(e) =>
            setClips(
              clips.map((c) => ({
                ...c,
                selected: e.target.checked,
              })),
            )
          }
        />
        <span>Clip</span>
        <span>Current name</span>
        <span>New name</span>
      </div>
      {clips.map((c, i) => {
        const m = c.meta;
        const error = issues.get(c.path);
        const update = (p: Partial<Meta>) =>
          m && edit(i, { meta: { ...m, ...p } });
        return (
          <div className="clip" key={c.path}>
            <input
              type="checkbox"
              aria-label={"Select " + c.name}
              checked={c.selected}
              onChange={(e) => edit(i, { selected: e.target.checked })}
            />
            <Thumb clip={c} />
            <span>{c.name}</span>
            {m ? (
              <section>
                <div className="row">
                  <input
                    aria-label={"New name for " + c.name}
                    aria-invalid={!!error}
                    value={m.filename}
                    onChange={(e) => update({ filename: e.target.value })}
                  />
                  {c.name.slice(c.name.lastIndexOf("."))}
                </div>
                {error && (
                  <small role="alert" className="warning">
                    {error}
                  </small>
                )}
                <details>
                  <summary>Metadata</summary>
                  <label>
                    Description
                    <textarea
                      value={m.description}
                      onChange={(e) => update({ description: e.target.value })}
                    />
                  </label>
                  <label>
                    Tags
                    <input
                      value={m.tags.join(",")}
                      onChange={(e) =>
                        update({ tags: e.target.value.split(",") })
                      }
                    />
                  </label>
                  {(["scene", "shot", "take"] as const).map((field) => (
                    <label key={field}>
                      {field}
                      <input
                        value={m[field] || ""}
                        onChange={(e) => update({ [field]: e.target.value })}
                      />
                    </label>
                  ))}
                </details>
              </section>
            ) : (
              <small>{c.error || "Not analysed"}</small>
            )}
          </div>
        );
      })}
    </div>
  );
}
