//! Generates deterministic simulated market-data JSON files under `tools/rustingale-mcp/data/`.

use std::fs;
use std::path::PathBuf;

use rustingale_mcp::market_data::generate_all_datasets;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data");
    fs::create_dir_all(&out_dir)?;

    let datasets = generate_all_datasets().map_err(std::io::Error::other)?;
    for ds in &datasets {
        let path = out_dir.join(ds.filename);
        fs::write(&path, format!("{}\n", ds.json_pretty))?;
        println!(
            "Wrote {} ({} bytes)",
            path.display(),
            ds.json_pretty.len() + 1
        );
    }
    Ok(())
}
