//! Thin Atomizer CLI (A1 + A2 Option A lab pour).
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use serde_json::json;

use atomizer::{
    atomize, pour_atomize_result, resolve_bind, supported_languages, AtomizerPaths, CoverageCtx,
};

#[derive(Parser, Debug)]
#[cfg_attr(
    windows,
    command(
        name = "Charge Windows Raybeam",
        about = "Atomizer / Charge Windows Raybeam — explicit roots; also invokable as atomizer; --pour writes under --surface"
    )
)]
#[cfg_attr(
    all(unix, not(windows)),
    command(
        name = "Charge Linux Raybeam",
        about = "Atomizer / Charge Linux Raybeam — explicit roots; also invokable as atomizer; --pour writes under --surface"
    )
)]
#[cfg_attr(
    not(any(windows, unix)),
    command(
        name = "atomizer",
        about = "Atomizer CLI — explicit roots; --pour writes under --surface"
    )
)]
struct Cli {
    #[arg(long, global = true, env = "ATOMIZER_SURFACE")]
    surface: Option<PathBuf>,

    #[arg(long, global = true, env = "ATOMIZER_SYMBOL_TABLES")]
    symbol_tables: Option<PathBuf>,

    #[arg(long, global = true, env = "ATOMIZER_LOCALROOT")]
    localroot: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    PathsShow,
    BindShow {
        #[arg(long)]
        path: Option<String>,
        #[arg(long)]
        language: Option<String>,
        #[arg(long)]
        source: Option<String>,
    },
    /// List manifest languages (A1-L inventory support).
    Languages,
    /// Atomize source. With --pour + --surface, write lab pour artifact (A2 Option A).
    Atomize {
        #[arg(long)]
        path: Option<String>,
        #[arg(long)]
        language: Option<String>,
        #[arg(long)]
        source: Option<String>,
        /// Write atomize JSON under {surface}/atomizer_pours/... (requires --surface).
        #[arg(long, default_value_t = false)]
        pour: bool,
    },
}

fn load_ctx(surface: Option<PathBuf>, symbol_tables: Option<PathBuf>) -> Result<CoverageCtx, String> {
    let paths = AtomizerPaths::from_explicit(surface, symbol_tables).map_err(|e| e.to_string())?;
    CoverageCtx::load(paths)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let surface = cli.surface.or(cli.localroot);

    match cli.command {
        Commands::PathsShow => match AtomizerPaths::from_explicit(surface, cli.symbol_tables) {
            Ok(p) => {
                println!("surface={}", opt_path(&p.surface));
                println!("symbol_tables={}", p.symbol_tables().display());
                println!("manifest={}", p.manifest_path().display());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("atomizer paths-show: {e}");
                ExitCode::from(2)
            }
        },
        Commands::BindShow {
            path,
            language,
            source,
        } => {
            let ctx = match load_ctx(surface, cli.symbol_tables) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("atomizer bind-show: {e}");
                    return ExitCode::from(2);
                }
            };
            let out = resolve_bind(
                &ctx,
                path.as_deref(),
                language.as_deref(),
                source.as_deref(),
                None,
            );
            println!("{}", serde_json::to_string_pretty(&out).unwrap());
            ExitCode::SUCCESS
        }
        Commands::Languages => {
            let ctx = match load_ctx(surface, cli.symbol_tables) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("atomizer languages: {e}");
                    return ExitCode::from(2);
                }
            };
            let langs = supported_languages(&ctx);
            println!("count={}", langs.len());
            for l in langs {
                println!("{l}");
            }
            ExitCode::SUCCESS
        }
        Commands::Atomize {
            path,
            language,
            source,
            pour,
        } => {
            if pour && surface.is_none() {
                eprintln!("atomizer atomize: --pour requires --surface or --localroot");
                return ExitCode::from(2);
            }
            let ctx = match load_ctx(surface.clone(), cli.symbol_tables) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("atomizer atomize: {e}");
                    return ExitCode::from(2);
                }
            };
            let path = path.unwrap_or_else(|| "<memory>".into());
            let src = source.unwrap_or_default();
            let mut out = atomize(&ctx, &src, &path, language.as_deref(), None);

            let mut pour_ok = true;
            if pour {
                let surf = surface.as_ref().unwrap();
                match pour_atomize_result(surf, &out) {
                    Ok(p) => {
                        if let Some(obj) = out.as_object_mut() {
                            obj.insert("pour_path".into(), json!(p.to_string_lossy()));
                        }
                    }
                    Err(e) => {
                        pour_ok = false;
                        if let Some(obj) = out.as_object_mut() {
                            obj.insert("pour_error".into(), json!(e));
                        }
                    }
                }
            }

            println!("{}", serde_json::to_string_pretty(&out).unwrap());
            let atomize_ok = out.get("ok").and_then(|v| v.as_bool()) == Some(true)
                && out.get("bind_status").and_then(|v| v.as_str()) == Some("bound")
                && out.get("payload_error").is_none();
            if atomize_ok && pour_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
    }
}

fn opt_path(p: &Option<PathBuf>) -> String {
    p.as_ref()
        .map(|x| x.display().to_string())
        .unwrap_or_else(|| "(unset)".into())
}
