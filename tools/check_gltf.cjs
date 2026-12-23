// Optional release check. Run from the checkout with the validator in NODE_PATH.
const fs = require("node:fs");
const path = require("node:path");
const validator = require("gltf-validator");

async function check(root) {
    if (!root) throw new Error("Usage: node tools/check_gltf.cjs <file.glb or directory>");
    const files = fs.statSync(root).isDirectory()
        ? fs.readdirSync(root, {recursive: true}).filter(f => f.endsWith(".glb")).sort().map(f => path.join(root, f))
        : [root];
    if (!files.length) throw new Error("No GLBs found in " + root);
    let errors = 0, warnings = 0, infos = 0, hints = 0;
    for (const file of files) {
        const {issues} = await validator.validateBytes(fs.readFileSync(file), {uri: file, maxIssues: 0});
        if (issues.truncated) throw new Error("Truncated validation for " + file);
        errors += issues.numErrors;
        warnings += issues.numWarnings;
        infos += issues.numInfos;
        hints += issues.numHints;
        if (issues.numErrors || issues.numWarnings) {
            console.error(file, issues.messages.filter(m => m.severity < 2).slice(0, 5));
        }
    }
    console.log(JSON.stringify({validator: validator.version(), files: files.length, errors, warnings, infos, hints}));
    if (errors || warnings) process.exitCode = 1;
}

check(process.argv[2]).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
