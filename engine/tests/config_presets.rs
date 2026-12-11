mod common;

use std::{fs, path::Path};

use spikebrain_engine::brain::{Brain, Config};

#[test]
fn every_preset_matches_its_reference_config() {
    // Mirrors Python resolve_options with PREVIOUS_DEFAULTS, INTEGRATED_OPTIONS,
    // and the named game_retention conditions, for one two-action menu.
    // test_rust_engine.py also checks these presets against the live Python definitions.
    let mut baseline = common::plain_config();
    baseline.seed = 0;
    baseline.menus = vec![2];
    baseline.relay_copies = 1;
    baseline.associative = true;
    baseline.systems = vec!["reward".into()];
    baseline.predictive_associations = true;

    let mut integrated = common::td_config(0);
    integrated.menus = vec![2];
    integrated.reward_td = false;

    let mut biological = integrated.clone();
    biological.synaptic_inertia = 64.0;
    biological.temporal_context = true;
    biological.uncertainty_pause = true;
    biological.context_gated_plasticity = true;

    let mut dungeon = biological.clone();
    dungeon.failed_action_brake = 3.5;
    dungeon.failed_action_decay = 0.90;
    dungeon.failure_jitter_gain = 0.35;

    let mut vte = biological.clone();
    vte.vte_lookahead = true;
    vte.vte_value_gain = 2.0;
    vte.vte_change_gain = 1.2;
    vte.forward_model_rate = 0.15;

    let mut vte_brake = vte.clone();
    vte_brake.failed_action_brake = 3.5;
    vte_brake.failed_action_decay = 0.90;
    vte_brake.failure_jitter_gain = 0.35;

    let mut referee = dungeon.clone();
    referee.vte_lookahead = true;
    referee.vte_value_gain = 1.0;
    referee.vte_change_gain = 0.5;
    referee.forward_model_rate = 0.15;
    referee.vte_habit_attenuation = 0.70;
    referee.vte_stall_uncertainty = true;
    referee.vte_max_depth = 6;
    referee.failed_action_decay = 0.985;
    referee.failed_action_clear_on_reward = true;
    referee.ignore_terminal_flag = true;
    referee.endogenous_omission_threshold = 0.15;
    referee.cue_triggered_replay = false;
    // #37 promoted TD bootstrapping; #43 promoted Local + tonic; #49 promoted endogenous segmentation.
    let mut referee_td = referee.clone();
    referee_td.ignore_terminal_flag = false;
    referee_td.endogenous_omission_threshold = 0.0;
    referee_td.endogenous_consecutive_omissions = 0;
    referee_td.reward_td = true;
    referee_td.td_discount = 1.0;
    referee_td.tonic_motor_drive = true;
    referee_td.vte_stall_uncertainty = false;
    let mut referee_local_tonic = referee_td.clone();
    referee_local_tonic.vte_stall_uncertainty = true;
    referee_local_tonic.exploration = "local-homeostatic".into();
    referee_td.tonic_motor_drive = true;
    referee_local_tonic.spiking_vte = true;
    referee_local_tonic.ignore_terminal_flag = true;
    referee_local_tonic.endogenous_omission_threshold = 0.15;
    referee_local_tonic.endogenous_consecutive_omissions = 2;
    referee_local_tonic.endogenous_omissions_require_same_action = true;
    referee_local_tonic.vte_rollout_depth = 2;
    let mut spiking_vte = referee_local_tonic.clone();
    spiking_vte.spiking_vte = true;
    spiking_vte.vte_stall_uncertainty = false;
    spiking_vte.ignore_terminal_flag = false;
    spiking_vte.endogenous_omission_threshold = 0.0;
    spiking_vte.endogenous_consecutive_omissions = 0;
    spiking_vte.endogenous_omissions_require_same_action = false;
    spiking_vte.vte_rollout_depth = 1;
    // #80 promotes three gated regime compartments into the named default presets only.
    referee_local_tonic.dendritic_branches = 3;
    referee_local_tonic.dendritic_competence_threshold = 0.20;
    referee_local_tonic.dendritic_require_volatility = true;
    let mut autonomous_continuous = referee_local_tonic.clone();
    autonomous_continuous.ignore_terminal_flag = true;
    autonomous_continuous.endogenous_omission_threshold = 0.15;
    autonomous_continuous.endogenous_consecutive_omissions = 2;
    let mut td_no_vte = referee_td.clone();
    td_no_vte.vte_stall_uncertainty = false;
    td_no_vte.vte_lookahead = false;
    td_no_vte.vte_habit_attenuation = 0.0;
    td_no_vte.tonic_motor_drive = false;
    let mut subgoal = referee.clone();
    subgoal.vte_stall_uncertainty = false;
    subgoal.ignore_terminal_flag = false;
    subgoal.endogenous_omission_threshold = 0.0;
    subgoal.endogenous_consecutive_omissions = 0;
    subgoal.reward_td = true;
    subgoal.subgoal_dopamine_gain = 0.35;
    let mut cue_replay = referee.clone();
    cue_replay.vte_stall_uncertainty = false;
    cue_replay.ignore_terminal_flag = false;
    cue_replay.endogenous_omission_threshold = 0.0;
    cue_replay.endogenous_consecutive_omissions = 0;
    cue_replay.cue_triggered_replay = true;

    let mut theta_decay90 = referee.clone();
    theta_decay90.vte_stall_uncertainty = false;
    theta_decay90.ignore_terminal_flag = false;
    theta_decay90.endogenous_omission_threshold = 0.0;
    theta_decay90.endogenous_consecutive_omissions = 0;
    theta_decay90.failed_action_decay = 0.90;
    theta_decay90.failed_action_clear_on_reward = false;

    let mut decay985_depth1 = referee.clone();
    decay985_depth1.vte_stall_uncertainty = false;
    decay985_depth1.ignore_terminal_flag = false;
    decay985_depth1.endogenous_omission_threshold = 0.0;
    decay985_depth1.endogenous_consecutive_omissions = 0;
    decay985_depth1.vte_max_depth = 1;
    decay985_depth1.vte_rollout_depth = 1;

    let mut expected = std::collections::BTreeMap::from([
        ("baseline.toml", baseline),
        ("integrated_previous.toml", integrated),
        // #43/#44 promote Local + tonic spiking VTE while preserving integrated_previous.
        ("integrated_default.toml", referee_local_tonic.clone()),
        ("spiking_vte.toml", spiking_vte),
        ("autonomous_continuous.toml", autonomous_continuous),
        ("vte_referee.toml", referee_local_tonic),
        ("subgoal_referee.toml", subgoal),
        ("vte_referee_td.toml", referee_td),
        ("td_brake_no_vte.toml", td_no_vte),
        ("cue_replay.toml", cue_replay),
        ("theta_sweep_decay90.toml", theta_decay90),
        ("decay985_depth1.toml", decay985_depth1),
        ("biological_64.toml", biological),
        ("dungeon_brake_3_5.toml", dungeon),
        ("vte_lookahead.toml", vte),
        ("vte_brake.toml", vte_brake),
    ]);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../configs");
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("toml") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        let config = Config::from_toml_file(&path).unwrap();
        config.validate().unwrap();
        assert_eq!(
            config.to_toml_string().unwrap(),
            expected.remove(name).unwrap().to_toml_string().unwrap(),
            "{name}"
        );
        Brain::new(config).unwrap();
    }
    assert!(
        expected.is_empty(),
        "missing presets: {:?}",
        expected.keys()
    );
}

#[test]
fn resolved_toml_preserves_wide_seeds_disabled_decay_and_float_bits() {
    let config = Config::from_toml_str(
        r#"
        seed = "-170141183460469231731687303715884105728"
        reward_pairing_decay = "off"
        action_recency_decay = 0.9000000000000001
        synaptic_inertia = -0.0
        "#,
    )
    .unwrap();
    let round_trip = Config::from_toml_str(&config.to_toml_string().unwrap()).unwrap();
    round_trip.validate().unwrap();
    assert_eq!(round_trip.seed, i128::MIN);
    assert_eq!(round_trip.reward_pairing_decay, None);
    assert_eq!(round_trip.readout_decay, None);
    assert_eq!(
        round_trip.action_recency_decay.to_bits(),
        0.9000000000000001_f64.to_bits()
    );
    assert_eq!(round_trip.synaptic_inertia.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(
        Config::from_toml_str("").unwrap().reward_pairing_decay,
        Some(0.5)
    );
    assert!(Config::from_toml_str("failed_action_break = 1.0").is_err());
}
