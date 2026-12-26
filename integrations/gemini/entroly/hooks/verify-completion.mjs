// Installed plugin hook only. Never consume hook stdin, transcripts or prompts.
// The host supplies trusted absolute paths and a preinstalled Python environment.
import { spawnSync } from "node:child_process";
import { realpathSync } from "node:fs";
import { isAbsolute } from "node:path";

const env = process.env;
const hold = "Entroly could not verify this build. Hold release and check the approved inputs.";

function review() {
  const root = env.ENTROLY_SOURCE;
  const contract = env.ENTROLY_VERIFICATION_CONTRACT;
  const artifact = env.ENTROLY_VERIFICATION_ARTIFACT;
  const evidence = env.ENTROLY_VERIFICATION_EVIDENCE;
  if (!root || !contract || !artifact || !isAbsolute(root) || !isAbsolute(contract)) return hold;
  if (realpathSync(root) !== realpathSync(process.cwd())) return hold;
  const args = ["-I", "-B", "-m", "entroly.independent_verification", "check",
    "--summary", "--contract", contract, "--artifact", artifact];
  if (evidence !== undefined) {
    if (!isAbsolute(evidence)) return hold;
    args.push("--evidence-source", evidence);
  }
  const result = spawnSync(process.platform === "win32" ? "python" : "python3", args, {
    cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"],
    windowsHide: true, timeout: 10000, maxBuffer: 4096,
  });
  if (result.error || ![0, 1].includes(result.status)) return hold;
  const { decision, coverage } = JSON.parse(result.stdout);
  const { verified, mandatory, source_bound } = coverage;
  if (![verified, mandatory].every(Number.isSafeInteger) ||
      mandatory <= 0 || verified < 0 || verified > mandatory ||
      source_bound !== (evidence !== undefined)) return hold;
  const summary = verified + "/" + mandatory + " mandatory rules verified" +
    (source_bound ? " with source evidence." : " within the structured contract.");
  if (result.status === 1 && decision === "block") return "Entroly blocked signoff. " + summary;
  if (result.status === 0 && decision === "accept_within_scope" && verified === mandatory)
    return "Entroly checked this build. " + summary + " Recheck before release.";
  return hold;
}

if (env.ENTROLY_VERIFY_ON_STOP === "1") {
  // Advisory only. A forced continuation can cause repeated agent turns.
  let systemMessage = hold;
  try { systemMessage = review(); } catch { /* keep paths and traces private */ }
  process.stdout.write(JSON.stringify({ systemMessage }));
} else {
  process.stdout.write("{}");
}
