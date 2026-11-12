"""Render one combined draft from measured evidence; pending fields stay pending.

Run in the bundled PDF environment (ReportLab and Matplotlib), separately from
the official model environments. This renderer does not run model inference.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape


def build(evidence, output):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    evidence,output=Path(evidence),Path(output)
    if output.exists():raise FileExistsError('Choose a fresh report output')
    styles=getSampleStyleSheet();styles['BodyText'].fontSize=10;styles['BodyText'].leading=14
    for name in ('Heading1','Heading2','Title'):styles[name].keepWithNext=True
    story=[];sources={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
        [('scripts/build_week4_report.py',Path(__file__)),
         ('eval/metrics.py',Path('eval/metrics.py')),
         ('eval/reports/week4/paper_draft.tex',Path('eval/reports/week4/paper_draft.tex'))]}
    assets=output.parent/(output.stem+'-assets')
    assets.mkdir(parents=True,exist_ok=True)
    def read(path):
        path=Path(path)
        if not path.exists():return None
        sources[str(path.relative_to(evidence)) if path.is_relative_to(evidence) else str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    def para(text,style='BodyText'):
        story.append(Paragraph(escape(str(text)),styles[style]))
        gap=Spacer(1,7);gap.keepWithNext=style.startswith('Heading') or style=='Title';story.append(gap)
    def table(rows,widths=None):
        cells=[[Paragraph(escape(str(value)),styles['BodyText']) for value in row] for row in rows]
        item=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        item.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7edf4')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.3,colors.lightgrey),
            ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
            ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.append(item);story.append(Spacer(1,10))
    def image(path,width=480):
        path=Path(path)
        if path.exists():
            from PIL import Image as PILImage
            with PILImage.open(path) as source:w,h=source.size
            story.append(Image(str(path),width=width,height=width*h/w));story.append(Spacer(1,8))
            sources[str(path.relative_to(evidence)) if path.is_relative_to(evidence) else str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    def fmt(value):return 'Pending' if value is None else f'{value:.4f}'
    from eval.confidence import load_failure_threshold
    failure_threshold = load_failure_threshold()
    read(Path('configs/failure_threshold.json'))
    owen_root = Path('submission/week4/student-b/student_b_final')
    owen_summaries = read(owen_root/'all_summaries.json')
    read(Path('submission/week4/student-b/collision_investigation/dev_collision_summary.json'))
    read(evidence/'completion_investigation.json')
    def threshold_text(proposal):
        return (f"Frozen failure rule accepted from Owen: planar ADE@6.4s > {failure_threshold:.2f} m. "
                "Equality is not failure. The original-model dev baseline has 60/300 failures (20%). "
                "The same threshold applies across selectors, K and temperatures; this is trajectory error, not safety failure.")
    execution=read(evidence/'execution_status.json') or {}
    run_records=read(evidence/'run_records.json') or {}
    gate=read(evidence/'go_nogo.json') or {}
    annotation=read(evidence/'annotation_score.json')
    single_review=read(evidence/'isaac_primary_reference_score.json')
    paired_review=read(evidence/'isaac_rohit_interannotator.json')
    saved_diagnostics=read(evidence/'saved_output_diagnostics.json')
    fog_repeat=read(evidence/'fog_repeat_status.json')
    fog_repeat_summary=read(evidence/'fog_repeat_summary.json')
    baseline_recheck=read(evidence/'baseline_watch_recheck.json')
    if saved_diagnostics:read(evidence/'saved_output_import_receipt.json')
    batch_protocol=read(evidence/'annotation_batch_protocol.json')
    batch_freeze=read(evidence/'annotation_freeze_record.json')
    teammate_parser=read(evidence/'teammate_parser_update.json')
    perturbation_validation=read(evidence/'perturbation_validation.json') or {}
    if batch_protocol and (batch_protocol.get('rows')!=150 or not batch_freeze or batch_freeze.get('rows')!=150):
        raise ValueError('Traceable annotation batch requires150 frozen rows')
    calibration=read(evidence/'calibration/summary.json')
    review_comparison=read(evidence/'adeniyi_review_comparison.json')
    review_diagnostics=read(evidence/'extractor_review_diagnostics.json')
    threshold_revision=read(evidence/'extractor_threshold_revision.json')
    threshold_impact=read(evidence/'extractor_threshold_evaluation_impact.json')
    reconciliation=read(evidence/'extractor_reconciliation_final.json')
    gt=read(evidence/'gt_status.json')
    probe=read(evidence/'input-probe/input_check.json')
    baseline=read(evidence/'model1_k1_baseline_summary.json')
    native_failure=read(evidence/'failure_investigation_summary.json')
    if baseline:
        with Path('configs/splits/dev.csv').open(newline='') as stream:
            dev_ids={row['clip_id'] for row in csv.DictReader(stream)}
        if (baseline.get('status')!='COMPLETE_K1_BASELINE_ONLY'
                or baseline.get('model')!='1' or baseline.get('k')!=1
                or baseline.get('requested_clips')!=300
                or baseline.get('successful_clips')!=300 or baseline.get('failed_clips')!=0
                or len(baseline.get('per_clip',[]))!=300
                or {row['clip_id'] for row in baseline['per_clip']}!=dev_ids
                or baseline['run']['status']!='complete'
                or baseline['run']['dataset_revision']!=Path('configs/dataset_revision.txt').read_text().strip()):
            raise ValueError('Standalone baseline requires all300 verified dev clips')
    baselines={}
    for path in sorted(evidence.glob('selection_*.json')):
        result=read(path)
        if result['clips']!=300:raise ValueError('Baseline summary requires all300 dev clips')
        model=result['headroom']['candidate_configuration']['model']
        baselines[model]=(result['default_mean_field_agreement'],result['default_says_stop_but_not_extracted_stop']['rate'])
    collision_review=read(evidence/'collision-review/summary.json')
    collision_sanity=read(evidence/'gt_collision_sanity.json')
    review_main=[];review_appendix=[]
    review_folder=evidence/('calibration-report' if (evidence/'calibration-report').exists() else 'calibration')
    review_sheet=evidence/'calibration/reviewer1.csv'
    if review_sheet.exists():
        with review_sheet.open(newline='') as stream:examples=list(csv.DictReader(stream))
        if len(examples)!=30 or len({r['clip_id'] for r in examples})!=30:
            raise ValueError('Require exactly30 distinct extractor review examples')
        sources[str(review_sheet.relative_to(evidence))]=hashlib.sha256(review_sheet.read_bytes()).hexdigest()
        for row in examples:
            if row['figure']!=row['clip_id']+'.png' or Path(row['figure']).name!=row['figure']:
                raise ValueError('Invalid review figure path')
            path=review_folder/row['figure']
            sources[str(path.relative_to(evidence)) if path.is_relative_to(evidence) else str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for group in sorted({r['group'] for r in examples}):
            subset=[r for r in examples if r['group']==group]
            if len(subset)!=5:raise ValueError('Require five review examples per group')
            review_main.extend(subset[:2]);review_appendix.extend(subset[2:])
    def review_pages(examples,title):
        per_page=3 if review_folder.name=='calibration-report' else 1
        for index,row in enumerate(examples):
            if index%per_page==0:
                story.append(PageBreak());para(title,'Heading1')
            if row['figure']!=row['clip_id']+'.png' or Path(row['figure']).name!=row['figure']:
                raise ValueError('Invalid review figure path')
            image(review_folder/row['figure'],width=480)
            para(f"{row['group']}: original review labels {row['provisional_long']} / {row['provisional_lat']} (0.5m source revision)" if threshold_revision else f"{row['group']}: provisional {row['provisional_long']} / {row['provisional_lat']}")
    para('Project 5: Week 4 Combined Report','Title')
    para('DRAFT: human validation and any unfinished experiments remain pending.','Heading2')
    para('Assigned task owners are named below. Recorded new Palmetto runs were executed under rvummad; unmerged teammate work is credited separately. This is a progress snapshot, not the final November 11 submission.')
    para('Key numbers','Heading2')
    checks=[['Check','Requirement','Measured status']]
    for key,label,threshold in [('check_a','(a) Oracle headroom','At least 20% lower ADE@6.4s'),
                                ('check_b','(b) Intent diversity','At least 15% of clips have 2+ intents'),
                                ('check_c','(c) Held-out parser','At least 85% accuracy in each field')]:
        result=gate.get(key)
        measured='Pending' if result is None else json.dumps(result,sort_keys=True)
        if key=='check_c' and single_review:
            measured='86.0% long /94.7% lat; single-reference, provisional'
            if paired_review:
                measured='86.0% long /94.7% lat; kappa 0.914 /0.991; provisional'
        if saved_diagnostics and key=='check_a' and owen_summaries:
            accepted=next(item for item in owen_summaries if item['configuration']=='model15_t06_k16')
            improvement=next(item['reduction_percent'] for item in accepted['headroom'] if item['k']==16)
            measured=f"T0.6: {improvement:.2f}% lower, {accepted['matched_dev_clips']}/300 matched; conditional"
        if saved_diagnostics and key=='check_b' and saved_diagnostics['diversity']:
            measured=' / '.join(f"{100*r['fraction_clips_with_two_or_more_parsed_intents']:.1f}%" for r in saved_diagnostics['diversity'].values())+' at T0.6/0.8/1.0; partial'
        checks.append([label,threshold,measured])
    for model,name in [('nvidia/Alpamayo-R1-10B','Alpamayo 1'),('nvidia/Alpamayo-1.5-10B','Alpamayo 1.5')]:
        agreement,stop=baselines.get(model,(None,None))
        measured=fmt(agreement)+' / '+fmt(stop)
        if saved_diagnostics:
            result=saved_diagnostics['baselines'].get('model1' if name=='Alpamayo 1' else 'model15')
            if result:
                measured=f"{100*result['mean_field_agreement']:.2f}% / {100*result['says_stop_but_moves_rate']:.2f}% ({result['valid_clips']}/300 clips)" if result['says_stop_but_moves_rate'] is not None else f"{100*result['mean_field_agreement']:.2f}% / n/a (no STOP texts)"
        checks.append([name,'Baseline field agreement / STOP-text, non-STOP-motion proxy',measured])
    checks.append(['Team GPU-hours','All owners allocated time','Pending; rvummad snapshot below'])
    table(checks,[110,170,220])
    used=sum(j.get('elapsed_seconds',0)*j.get('allocated_gpus',0) for j in execution.get('gpu_jobs',[]))/3600
    budget=execution.get('gpu_budget_seconds',36000)/3600
    para(f'Tracked Week 4 GPU allocation: {used:.4f} GPU-hours. Hard task budget: {budget:g} GPU-hours. Other team usage must be supplied before treating this as the team-wide total.')
    if execution.get('checked_utc'):para('Allocation accounting checked at '+execution['checked_utc']+('. All tracked GPU allocations are closed.' if execution.get('allocations_closed') else '. Active jobs continue accruing time.'))
    if baseline:
        scores=baseline['strata']['all']['metrics']
        para(f"Alpamayo 1 K=1 baseline: 300/300 valid dev clips; ADE@6.4s {scores['ade_6.4s']:.4f} m; FDE@6.4s {scores['fde_6.4s']:.4f} m. Full-dev cross-model trajectory comparisons remain pending.")
    if execution.get('gpu_failure_note') and not saved_diagnostics:para(execution['gpu_failure_note'])
    if calibration:
        agreement=calibration.get('turn_only_joint_agreement')
        label='Pending' if agreement is None else f'{agreement*100:.2f}%'
        para(f"Real-future export: {calibration['clips']} clips; TURN-only split consistency {label}. Co-owners retain the original 0.5m nudge rule and report reconciliation complete. Review provenance and collision limits appear in their sections." if saved_diagnostics else f"Real-future export: {calibration['clips']} clips. Instructor TURN-only split comparison: {label} joint agreement. Owen completed one 30-example review; Adeniyi supplied a second reading with disclosed AI assistance and prior exposure to four Owen rows. Owen now reports all25 disputed/uncertain field judgments reconciled under the original0.5m rules. The original review-independence limits remain; this split consistency rate is not extractor accuracy.")
    story.append(PageBreak())
    para('Student A: Zach, sampling and diversity','Heading1')
    para('Source: scripts/run_week4_sweep.py and sampling/sample.py, PR11. Run sidecars and failed attempts are preserved in submission/week4/evidence.')
    para('Evaluation uses the fixed300-clip dev split. The1000-clip test split is reserved for frozen settings; ground-truth extraction for extractor calibration follows the assignment.')
    if probe:para('Verified setup evidence: real CPU uint8 camera inputs, matching official/egomotion-only futures, and image perturbations before model preprocessing. Clean/noisy K8 smoke stages passed; the full sweep is separate.')
    if run_records:
        rows=[['Recorded attempt','Requested clips','Valid clips','Failed clips','Status']]
        for name,record in sorted(run_records.items()):
            if record.get('requested_clips')!=300:continue
            rows.append([name,record.get('requested_clips'),record.get('successful_clips'),record.get('failures'),record.get('status')])
        table(rows,[235,65,65,65,70])
    if native_failure:
        para('Native-format investigation','Heading2')
        para('Fresh official inputs and cached inputs produced identical preprocessing on two dev clips. On one known failing clip, a direct official API call and our wrapper produced identical 170-token output, extracted reasoning, trajectories and rotations. Both lacked the reasoning-end and trajectory-start markers; increasing the earlier token cap from 256 to 512 did not resolve that case.')
        para('Source: submission/week4/failure-investigation and scripts/diagnose_generation.py, PR11. The isolated control allocated 91 GPU-seconds. No production sampler or model source was changed. This reproduces one native failure under the recorded SDPA settings; other failure causes and attention backends remain untested. Instructor handling guidance is pending.')
    para('Both models use top-p 0.98, base seed 42 and graphs off. Required runs are K=1 at T=0.6 and K=16 at T=0.6, 0.8 and 1.0 for both models, plus K=32 at T=1.0 for Alpamayo 1.5.')
    diversity_rows=[['Model / T / K','Clips','Unique text mean / median','Unique intent mean / median','Pairwise ADE mean / median (m)']]
    diversity_results=[]
    for path in sorted(evidence.glob('diversity_*.json')):
        result=read(path);config=result['configuration'];stats=result['statistics']
        if result['clips']!=300:raise ValueError('Do not mix historical ten-clip diagnostics into full-dev results')
        cells=[]
        for field in ('distinct_reasoning_strings','distinct_parsed_intents','mean_pairwise_ade_m'):
            stat=stats.get(field)
            cells.append('Pending' if stat is None else f"{stat['mean']:.2f} / {stat['median']:.2f}")
        diversity_rows.append([f"{config['model'].split('/')[-1]} / {config['temperature']} / {result['k']}",result['clips'],*cells])
        diversity_results.append((path,result))
    if len(diversity_rows)==1:diversity_rows.append(['Requested sweep','n/a','Pending','Pending','Pending'])
    table(diversity_rows,[190,40,85,90,95])
    if saved_diagnostics and saved_diagnostics['diversity']:
        para('Alpamayo 1.5: saved valid-group diversity', 'Heading2')
        para('New diagnostics use Isaac’s preserved parser snapshot '+saved_diagnostics['parser_sha256']+'. These rows use all valid K=16 groups independently of K=1 coverage. Historical rows above retain their original parser; selection and trajectory results are unchanged.')
        rows=[['T','Valid / failed','2+ intents','Text mean / median','Intent mean / median','Pairwise ADE mean / median (m)']]
        for name,result in saved_diagnostics['diversity'].items():
            stats=result['statistics']
            cells=[f"{stats[field]['mean']:.2f} / {stats[field]['median']:.2f}" for field in ('distinct_reasoning_strings','distinct_parsed_intents','mean_pairwise_ade_m')]
            rows.append([result['configuration']['temperature'],f"{result['clips']} / {result['failed_clips']}",f"{result['clips_with_two_or_more_intents']}/{result['clips']} ({100*result['fraction_clips_with_two_or_more_parsed_intents']:.1f}%)",*cells])
            diversity_results.append((Path('saved_'+name),result))
        table(rows,[30,70,110,90,90,110])
        para('Limitations: percentages condition on valid outputs, not all 300 requested dev clips. The parser remains provisionally validated. No full-dev best temperature or go/no-go decision is inferred.')
    for path,result in diversity_results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(8.5,2.8))
        for ax,field,label in zip(axes[:2],('distinct_reasoning_strings','distinct_parsed_intents'),('Distinct text strings','Distinct parsed intents')):
            stat=result['statistics'].get(field)
            if stat:
                counts=stat['counts'];values=sorted(map(int,counts))
                ax.bar(values,[counts[str(v)] for v in values]);ax.set(xlabel=label,ylabel='Dev clips')
        axes[2].hist(result['statistics']['mean_pairwise_ade_m']['distribution'],bins=20)
        axes[2].set(xlabel='Mean pairwise ADE (m)',ylabel='Dev clips')
        fig.suptitle(f"{result['configuration']['model'].split('/')[-1]}: K={result['k']}, T={result['configuration']['temperature']}; {result['clips']} valid dev clips")
        fig.tight_layout();chart=assets/(path.stem+'-distributions.png');fig.savefig(chart,dpi=160);plt.close(fig)
        story.append(Image(str(chart),width=500,height=165));story.append(Spacer(1,8))
        fraction=result.get('fraction_clips_with_two_or_more_parsed_intents')
        if fraction is not None:para(f"Clips with at least two parsed intents: {100*fraction:.2f}%. Parser validation remains pending.")
    para('Limitations: parsed-intent statistics remain provisional until parser validation is complete.')
    if saved_diagnostics:
        para('Standalone K=1 baseline consistency', 'Heading2')
        para('Both models use K=1, T=0.6, seed 42, all valid baseline clips and the same latest Isaac parser plus canonical extractor. These denominators are independent of K=16 intersections.')
        rows=[['Model','Valid /300','Mean field agreement','STOP text / non-STOP motion','STOP-text motion mismatch']]
        for model,result in saved_diagnostics['baselines'].items():
            rate=result['says_stop_but_moves_rate']
            rows.append(['Alpamayo 1' if model=='model1' else 'Alpamayo 1.5',result['valid_clips'],f"{100*result['mean_field_agreement']:.2f}%",f"{result['stop_text_clips']} / {result['non_stop_motion_clips']}",'n/a (no STOP texts)' if rate is None else f'{100*rate:.2f}%'])
        table(rows,[90,65,105,135,105])
        para('Field agreement averages the specified-field score, including partial credit and neutral 0.5 when no dimension is specified. “Says-stop-but-moves” means text STOP with extractor long != STOP; the denominator is STOP-text clips, not all clips. STOP means at least one second below 0.5m/s anywhere in the horizon. This is a motion-label proxy, not human-verified physical stopping. The missing Alpamayo 1.5 baseline clip remains excluded and recorded.')
    para('Student B: Owen, headroom and collision','Heading1')
    para('Source: eval/headroom.py, eval/collision.py and scripts/review_gt_collisions.py, PR11. Collision case studies are diagnostics, not validated model collision rates.')
    if owen_summaries:
        para("Owen's accepted Week 4 results", 'Heading2')
        para('Accepted contribution by Owen Rogers, B-Week-4 commit 8f12b256a470af0fd4e6e45ab746dbd520675ca1. Evaluation and collision analysis used saved outputs on CPU, with zero additional GPU-hours. Source tables, per-clip errors, exclusions, plots and original code snapshots are preserved in submission/week4/student-b. These results take precedence for Owen’s contribution; previous team outputs remain archived.')
        with (owen_root/'all_headroom.csv').open(newline='') as stream:
            owen_rows=list(csv.DictReader(stream))
        sources[str(owen_root/'all_headroom.csv')]=hashlib.sha256((owen_root/'all_headroom.csv').read_bytes()).hexdigest()
        rows=[['Model / T / K','Matched / 300','Default','Random','Oracle','Reduction / 95% CI']]
        for item in owen_summaries:
            k=max(x['k'] for x in item['headroom'])
            match=[r for r in owen_rows if r['configuration']==item['configuration'] and int(r['k'])==k and r['stratum']=='all' and r['metric']=='ade_6.4s']
            means={r['method']:float(r['mean_m']) for r in match}
            reduction=item['headroom'][-1]
            model='1.5' if '1.5' in item['model'] else '1'
            rows.append([f"{model} / {item['temperature']} / {k}",str(item['matched_dev_clips']),*[f"{means[m]:.5f}" for m in ('default','random','oracle')],f"{reduction['reduction_percent']:.2f}% [{reduction['ci95_percent'][0]:.2f}, {reduction['ci95_percent'][1]:.2f}]"])
        table(rows,[95,75,65,65,65,135])
        para('ADE@6.4s in meters. Only original Alpamayo 1, T=0.6, K=16 has all 300 matched dev clips. The other six rows are conditional diagnostics and cannot establish a best temperature or the incomplete full-dev go/no-go checks. Bootstrap intervals use 5,000 paired clip resamples. Missing outputs can bias conditional comparisons.')
        para('Matched counts are 300, 299, 299, 296, 286, 254 and 239. Alpamayo 1.5 candidate sampling counts are 297, 287, 254 and 239; intersecting with its 299-valid K=1 baseline gives the matched counts above. Do not equate successful sampling with matched evaluation coverage.')
        for item in owen_summaries:
            para(item['configuration']+' oracle scaling', 'Heading2')
            image(owen_root/item['configuration']/'oracle_curves.png',width=480)
        para(threshold_text(None))
        para('Owen collision investigation: 242/300 dev clips have full obstacle coverage, 33 partial and 25 unavailable. Five of the 242 fully covered ground-truth trajectories overlap boxes (2.07%). The five cases were investigated; raw-frame checks show transformation/interpolation cannot be their sole cause. Box identity and footprint conventions remain unresolved. Saved overlap rates are unvalidated diagnostics, not physical collision rates.')
        para('The earlier 30/1080 overlap result below covers fully observed clips across the 1300-clip export. Its denominator is different from Owen’s dev-only 5/242 result. Neither establishes collision validity.')
    if baseline:
        para('Completed original-model K=1 baseline','Heading2')
        metrics=['ade_1s','fde_1s','ade_3s','fde_3s','ade_6.4s','fde_6.4s']
        table([['Cohort / clips','ADE 1s','FDE 1s','ADE 3s','FDE 3s','ADE 6.4s','FDE 6.4s']]+
              [[{'all':'All dev','stop_or_deceleration':'Stop/deceleration','turn_or_lane_change':'Turn/lane change','neither':'Neither flag'}.get(name,name)+' / '+str(item['clips']),*[fmt(item['metrics'][key]) for key in metrics]]
               for name,item in baseline['strata'].items()],[140,60,60,60,60,60,60])
        para('This is the requested 300-dev K1/T0.6 baseline, not a headroom or cross-model comparison. Only 300 dev futures were evaluated; the 1000 test futures were excluded from performance metrics. Source: model1_k1_baseline_summary.json, with raw run records and input/source hashes.')
        para(threshold_text(baseline['failure_threshold_proposal']))
    if owen_summaries:
        para('The following selector tables use the restored co-owner-finalized0.5m extractor, frozen parser and2.95m failure rule on all300 complete original-model dev clips. The1.0m run is retained only as a comparison. Owen’s accepted headroom tables use his own random draws and bootstrap; oracle/default trajectory errors do not depend on this extractor change. Earlier selector outputs are archived separately.')
    for path in sorted(evidence.glob('selection_*.json')):
        result=read(path)
        if result['clips']!=300:raise ValueError('Selection results must cover all 300 dev clips')
        config=result['headroom']['candidate_configuration']
        para(f"{config['model']}, temperature {config['temperature']}, K={result['headroom']['candidate_k']}",'Heading2')
        rows=[['Method','ADE 1s','FDE 1s','ADE 3s','FDE 3s','ADE 6.4s','FDE 6.4s']]
        full=result['headroom']['curves'][-1]['strata']['all']['methods']
        metrics={method:full[method] for method in ('default_single_sample','random_of_k_10_draws','oracle_best_of_k')}
        metrics.update(result['selection_metrics'])
        labels={'default_single_sample':'Default K=1','random_of_k_10_draws':'Random (10 draws)','oracle_best_of_k':'Oracle (ADE@6.4s)'}
        for method,values in metrics.items():rows.append([labels.get(method,method),*[fmt(values.get(k)) for k in ['ade_1s','fde_1s','ade_3s','fde_3s','ade_6.4s','fde_6.4s']]])
        table(rows,[140,60,60,60,60,60,60])
        para(result['headroom']['oracle_criterion'])
        strata=result['headroom']['curves'][-1]['strata']
        rows=[['Cohort / clips','Default','Random','Oracle','V0','V1','V2']]
        for name,item in strata.items():
            methods=item['methods'];selected=result['selection_strata'][name]['methods']
            rows.append([name.replace('_',' ')+' / '+str(item['clips']),
                *[fmt(methods[m]['ade_6.4s']) for m in ('default_single_sample','random_of_k_10_draws','oracle_best_of_k')],
                *[fmt(selected[v]['metrics']['ade_6.4s']) for v in ('V0','V1','V2')]])
        para('ADE@6.4s by cohort (m)','Heading2');table(rows,[170,55,55,55,55,55,55])
        para(result['headroom']['strata_note'])
        rows=[['Paired ADE@6.4s difference (m)','Mean','95% CI lower','95% CI upper']]
        for label,key in [('Oracle minus default','oracle_minus_default_ade_6.4s_95ci'),
                          ('Oracle minus random','oracle_minus_random_ade_6.4s_95ci')]:
            ci=strata['all'][key]
            rows.append([label,*[fmt(ci[k]) for k in ('mean_difference','ci_lower','ci_upper')]])
        for variant in ('V0','V1','V2'):
            ci=result['selection_strata']['all']['methods'][variant]['paired_minus_default_95ci']['ade_6.4s']
            rows.append([variant+' minus default',*[fmt(ci[k]) for k in ('mean_difference','ci_lower','ci_upper')]])
        from eval.metrics import paired_bootstrap_ci
        ci=paired_bootstrap_ci([r['metrics']['V2']['ade_6.4s'] for r in result['per_clip']],
                               [r['metrics']['V0']['ade_6.4s'] for r in result['per_clip']])
        rows.append(['V2 minus trajectory-only V0',*[fmt(ci[k]) for k in ('mean_difference','ci_lower','ci_upper')]])
        table(rows,[230,90,90,90])
        relative=strata['all']['oracle_relative_improvement_over_default_95ci']
        if owen_summaries and config['model'] in ('1','nvidia/Alpamayo-R1-10B') and config['temperature']==0.6:
            accepted=next(x for x in owen_summaries if x['configuration']=='model1_t06_k16')['headroom'][-1]
            relative=dict(relative_improvement=accepted['reduction_percent']/100,ci_lower=accepted['ci95_percent'][0]/100,ci_upper=accepted['ci95_percent'][1]/100)
        if all(relative.get(key) is not None for key in ('relative_improvement','ci_lower','ci_upper')):
            para(f"Oracle relative ADE@6.4s improvement over saved K=1: {100*relative['relative_improvement']:.2f}% (paired 95% CI {100*relative['ci_lower']:.2f}% to {100*relative['ci_upper']:.2f}%).")
        else:para('Relative improvement interval unavailable: '+relative.get('note','See source record.'))
        para('Paired 95% intervals resample aligned dev clips; negative differences favor the first method. An interval containing zero does not establish a difference. Parser and extractor validation remain pending. '+result['headroom']['bootstrap_note'])
        defaults=result['default_says_stop_but_not_extracted_stop']
        rows=[['Selected sample','Field agreement','STOP texts','Non-STOP motion rate'],
              ['Default',fmt(result['default_mean_field_agreement']),defaults['text_stop_clips'],
               'n/a' if defaults['rate'] is None else fmt(defaults['rate'])]]
        for variant,item in result['selection_strata']['all']['methods'].items():
            rate=item['says_stop_but_not_extracted_stop_rate']
            rows.append([variant,fmt(item['mean_field_agreement']),item['text_stop_clips'],
                         'n/a' if rate is None else fmt(rate)])
        table(rows,[120,110,90,180])
        para('The last rate uses only selected STOP-text clips as its denominator; n/a means no STOP texts. Motion labels are provisional extractor outputs, not verified physical stopping judgments.')
        collision=result['collisions']
        gt_rate=collision.get('ground_truth_collision_rate')
        para(f"Unvalidated collision proxy: {collision['covered_clips']}/{result['clips']} dev clips covered; ground-truth overlap rate {'n/a' if gt_rate is None else f'{100*gt_rate:.2f}%'}; status {collision['status']}.")
        if collision.get('method_collision_rates'):
            table([['Method','Unvalidated overlap rate']]+
                  [[method,f'{100*rate:.2f}%'] for method,rate in collision['method_collision_rates'].items()],[300,200])
        para(threshold_text(result['headroom']['failure_threshold']))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.3))
        for method in ('default_single_sample','random_of_k_10_draws','oracle_best_of_k'):
            axes[0].plot([r['k'] for r in result['headroom']['curves']],
                [r['strata']['all']['methods'][method]['ade_6.4s'] for r in result['headroom']['curves']],label=labels[method],marker='o',markersize=3)
        axes[0].set_xticks([r['k'] for r in result['headroom']['curves']])
        axes[0].set(xlabel='K',ylabel='ADE@6.4s (m)');axes[0].legend(fontsize=8);axes[0].grid()
        curve=result['confidence']['curve']
        usable=[r for r in curve if r['selected_failure_risk'] is not None]
        axes[1].plot([r['coverage'] for r in usable],[r['selected_failure_risk'] for r in usable],label='Retained selection risk',marker='o',markersize=3)
        axes[1].plot([r['coverage'] for r in curve],[r['fallback_failure_rate'] for r in curve],label='K=1 fallback policy risk',marker='o',markersize=3)
        axes[1].set(xlabel='Coverage',ylabel='Failure fraction',xlim=(0,1),ylim=(0,1));axes[1].legend(fontsize=8);axes[1].grid()
        fig.tight_layout();chart=assets/(path.stem+'.png');fig.savefig(chart,dpi=160);plt.close(fig)
        story.append(Image(str(chart),width=500,height=194));story.append(Spacer(1,8))
        para('Confidence operating points retain whole tied-score groups. The fallback curve uses saved K=1 predictions for rejected clips; its behavior is empirical and no conservative or safety claim is made. The failure definition is frozen at ADE@6.4s > 2.95 m; confidence operating thresholds remain provisional.')
    if not list(evidence.glob('selection_*.json')):para('Full-dev K>1 comparisons are pending complete matching candidate and baseline outputs. The standalone K=1 baseline above is a separate completed result.' if baseline else 'Full-dev trajectory evaluation is pending complete aligned model outputs and ground truth.')
    para('Limitations: collision rates require temporal coverage and a satisfactory ground-truth sanity check; the proxy uses autogenerated logged, non-reactive boxes.')
    if collision_sanity:
        para(f"Ground-truth sanity: {collision_sanity['gt_collision_clips']}/{collision_sanity['covered_clips']} fully covered clips overlap ({collision_sanity['gt_collision_rate']*100:.2f}%). This is not nearzero; the proxy remains unvalidated.")
    if collision_review:
        para('Ground-truth case investigation: '+collision_review['status'])
        para(collision_review['limitations'])
        for case in collision_review['cases'][:3]:
            image(evidence/'collision-review'/case['figure'],width=460)
    para('Owen November11 collision follow-up', 'Heading2')
    para('Owen corrected a local rectangle-orientation interpolation defect and reports10 passing collision/adapter tests, including half-turn equivalence and common rigid-transform invariance. His addendum states that the archived alignment already handled half-turn equivalence correctly. Inspection confirms the active team interpolation already uses that equivalence, so no incompatible local adapter was substituted.')
    para('All five ground-truth overlaps remain reproducible in raw timestamp-local labels and corrected geometry:5/242 fully covered dev clips (2.07%), with33 partial and25 unavailable clips excluded. No boxes were removed and no unsupported footprint shifts were applied. Actor identity and vehicle-reference conventions remain unresolved. Model overlap rates remain unvalidated diagnostics, not physical collision rates.')
    para('Team follow-up, November11: the saved dev check reproduces the same five clip IDs and ground-truth hash. Official AlpaSim documentation places the rig origin at the rear axle; the NVIDIA PhysicalAI converter offsets the ego box center using vehicle metadata. Our centered footprint therefore needs reference-point validation. Raw automobile tracks125,471 and227 lie near the ego center and are possible self-labels, without confirmed identity. No track was removed or production geometry changed. Pinned source links and the reproduction are in completion_investigation.json.')
    para('Student C: Isaac, parser validation','Heading1')
    para('Source: parsing/intent.py, parsing/annotation_guidelines.md and scripts/score_annotations.py, PR11. Expected parser and guideline hashes are recorded in configs/parser_v3_candidate.json.')
    para('Parser v3 uses UNSPECIFIED for omitted dimensions, explicit KEEP and separate NUDGE classes. Agreement excludes UNSPECIFIED/UNKNOWN text fields, awards the required partial credit, and is neutral at 0.5 when neither field is specified.')
    if teammate_parser and not single_review:
        para('Isaac confirms that about 20% of the original 150 texts were used for schema development. All original texts and the prior traceable batch are therefore excluded from the replacement. The annotation candidate is parsing.intent_v3:parse_intent, snapshotted from main before batch selection. Existing selection/diversity results still use frozen parsing.intent:parse_intent. No candidate adoption or held-out scoring has occurred.')
    if batch_protocol and not single_review:
        para('A traceable 150-text batch is ready: 75 texts per model, from the closed K16/T0.8 attempts. All selected texts match raw dev clip/sample IDs, with no normalized duplicates or overlap with 339 known prior/development texts. Both independent reviewer sheets are blank; team freeze confirmation and human labels remain pending.')
        para('Language screening strata: '+json.dumps(batch_protocol['strata'],sort_keys=True)+'. Every five-text/model language target is met. These strata guide sampling and are not human intent labels.')
        para('Batch created: '+batch_freeze.get('frozen_utc',batch_freeze.get('created_utc'))+'. Give Isaac annotator1_packet.zip and Rohit annotator2_packet.zip from submission/week4/annotation/traceable_150_clean after confirming the parser and guidelines freeze. Compute kappa before adjudication; score the parser afterward. Keep coordinator provenance out of the blind packets.')
    if annotation:
        for field in ('long','lat'):
            para(field+': accuracy '+fmt(annotation['parser_accuracy'][field]['accuracy'])+
                 ', kappa '+fmt(annotation['inter_annotator'][field]['kappa']))
            matrix=annotation['parser_accuracy'][field]['confusion_matrix'];labels=list(matrix)
            abbreviations={'STOP':'S','DECELERATE':'D','MAINTAIN':'M','ACCELERATE':'A','UNSPECIFIED':'U','UNKNOWN':'?',
                           'KEEP':'K','NUDGE_LEFT':'NL','NUDGE_RIGHT':'NR','LANE_CHANGE_LEFT':'LCL',
                           'LANE_CHANGE_RIGHT':'LCR','TURN_LEFT':'TL','TURN_RIGHT':'TR'}
            table([['Human / parser',*[abbreviations[x] for x in labels]]]+
                  [[label,*[matrix[label][x] for x in labels]] for label in labels],[130]+[370/len(labels)]*len(labels))
            para('Columns: '+', '.join(f'{abbreviations[x]}={x}' for x in labels))
            para('Common errors: '+json.dumps(annotation['parser_accuracy'][field]['common_error_pairs']))
    elif single_review:
        para('Primary reference: Isaac’s 150 annotations', 'Heading2')
        para('The user selected Isaac Rostron’s uploaded 150-row sheet as the primary working reference. Source: parsing/v3_annotation1.csv and parsing/intent_v3.py at main df8837ef4e94857871b3bb38b813343bb366cb66. Original files are preserved in submission/week4/annotation/isaac_primary_reference/source. Only the annotation-date format was normalized in the working copy.')
        table([['Field','Matches /150','Reference accuracy','Numerical 85% target'],['Longitudinal',single_review['results']['long']['correct'],'86.0%','Above target'],['Lateral',single_review['results']['lat']['correct'],'94.7%','Above target']],[150,110,110,130])
        if paired_review:
            para('Rohit returned a completed second sheet for the same150 exact IDs and texts on November11. Both original sheets are preserved. The earlier Rohit workbook covered different texts and was not used in this comparison.')
            rows=[['Field','Exact matches /150','Observed agreement','Cohen kappa']]
            for field,label in [('long','Longitudinal'),('lat','Lateral')]:
                item=paired_review['inter_annotator'][field]
                rows.append([label,item['agreed'],f"{100*item['observed_agreement']:.2f}%",f"{item['kappa']:.4f}"])
            table(rows,[150,110,130,110])
            para('Kappa is unweighted and nominal, computed before reconciliation across all schema labels, including UNSPECIFIED and UNKNOWN. Nine longitudinal and one lateral judgments differ, on10 texts. These include STOP versus DECELERATE and KEEP versus LANE_CHANGE; original differences are retained in annotation/isaac_rohit_comparison/disagreements.csv. Per user instruction, Isaac remains the primary reference and his parser accuracy above is unchanged. This reference choice is not joint adjudication.')
        else:
            para('These numbers reproduce Isaac’s saved prediction comparison and a direct run of the same latest parser snapshot against his annotations. Rohit’s completed sheet is secondary: it labels a different 150 texts with zero normalized text overlap, so identical R001-R150 IDs cannot support rowwise agreement, Cohen kappa or joint adjudication.')
        para('Validation status: '+('Two matching reviewer sheets are complete; Isaac remains the selected reference. ' if paired_review else 'One annotator supplies the reference. ')+'This is the earlier superseded traceable batch; 10 normalized texts overlap the original 150 exclusion set, which had partial schema-development use with exact development IDs unavailable. Parser freeze timing and untouched-batch eligibility remain unconfirmed. Both percentages exceed 85% numerically, but the formal held-out requirement is not established. Historical selection/diversity results retain their original frozen parser. New saved-output diagnostics identify their own parser snapshot.')
        abbreviations={'STOP':'S','DECELERATE':'D','MAINTAIN':'M','ACCELERATE':'A','UNSPECIFIED':'U','UNKNOWN':'?', 'KEEP':'K','NUDGE_LEFT':'NL','NUDGE_RIGHT':'NR','LANE_CHANGE_LEFT':'LCL','LANE_CHANGE_RIGHT':'LCR','TURN_LEFT':'TL','TURN_RIGHT':'TR'}
        for field,label in [('long','Longitudinal'),('lat','Lateral')]:
            para(label+' confusion matrix against Isaac', 'Heading2')
            item=single_review['results'][field];matrix=item['confusion_matrix'];values=list(matrix)
            table([['Reference / parser',*[abbreviations[v] for v in values]]]+[[v,*[matrix[v][x] for x in values]] for v in values],[130]+[370/len(values)]*len(values))
            para('Columns: '+', '.join(abbreviations[v]+'='+v for v in values))
            pairs=item['common_errors'][:10]
            table([['Reference label','Parser label','Count']]+[[r['reference'],r['parser'],r['count']] for r in pairs],[200,200,100])
        para(('Inter-annotator kappa is recorded above; no jointly adjudicated final labels were generated. ' if paired_review else 'No inter-annotator kappa or adjudicated final labels were generated. ')+'No parser changes were made using the scored rows. The clean replacement batch remains available if a compliant fresh validation is required; it is not silently combined with Isaac’s reference.')
    else:para('Two independent human sheets, adjudication, kappa and held-out accuracy are pending. No model-generated labels substitute for those reviews.')
    para('Limitations: batch eligibility, independence and freeze timing need protocol evidence in addition to source hashes.')
    para('Student D: Adeniyi and Owen, extractor','Heading1')
    para('Source: scripts/extract_gt_intents.py, selection/traj_intent.py and scripts/calibrate_extractor.py, PR11. Adeniyi PR12 supplies an unmerged exporter and draft with a different nudge policy; it was reviewed and not substituted for the instructor policy.')
    para('Ground-truth export: '+('Pending' if gt is None else f"{gt['successful_clips']} / {gt['requested_clips']} clips; status {gt['status']}"))
    if threshold_revision:
        para('Co-owner final thresholds and reconciliation', 'Heading2')
        para('Owen’s November11 addendum and finalized records on B-Week-4 commit9ae6d8bc8528f5873988249f2f0575b30881a5a7 report that Owen and Adeniyi retained all14 original parameters. The final CSV records both names and November11. The canonical nudge range is restored to0.5-2.0m with heading change below15 degrees, matching the instructor specification and the reviewed extractor. The earlier user-directed1.0m revision remains archived as a comparison; it is not the co-owners’ approved version.')
        table([['Setting','Final retained value'],['Nudge peak / heading','0.5-2.0m / below15 degrees'],['Lane-change final offset / heading','2.0-5.0m / below20 degrees'],['Turn heading / travel','At least30 degrees / at least5m'],['Stop speed / duration','Below0.5m/s / at least1s'],['Deceleration drop / window / spacing','At least2m/s /0.5s /2s'],['Acceleration final minus current speed','Greater than1m/s']],[260,240])
        para('All1300 saved futures reproduce the original reviewed labels. Restoring0.5m reverses162 NUDGE-to-UNKNOWN changes from the1.0m comparison:47 dev and115 test. Current counts are NUDGE_LEFT140, NUDGE_RIGHT166, UNKNOWN267 and KEEP383. Longitudinal, TURN and LANE_CHANGE labels remain unchanged; split consistency remains98.9231% TURN-only and87% including lane changes. Test futures were used only for the assigned extractor validation, without model test performance evaluation.')
        table([['Result','Canonical0.5m','Archived1.0m'],['NUDGE_LEFT',140,67],['NUDGE_RIGHT',166,77],['UNKNOWN',267,429],['V2 ADE@6.4s on300 dev clips','1.4985m','1.5114m'],['Default field agreement','0.4425','0.4342']],[240,130,130])
        para('The complete original-model dev selector evaluation is restored and checked against the0.5m source. Relative to1.0m, V0/V1 choices are unchanged and V2 differs on2/300 clips. Updated confidence, STOP-motion and collision summaries use the canonical version. The2.95m failure threshold is unchanged. No GPU inference was added. Both versions and their producing source hashes are preserved.')
        para('Owen reports all9 clear disagreements and16 uncertain field judgments resolved: retain the original labels as correct under the agreed geometric rules, with semantic limitations documented. These are25 field judgments, not25 different clips. The25-row reconciliation CSV preserves original judgments, final decisions, both names, date and reviewed extractor hash. This reported reconciliation does not establish population accuracy or fully independent human-review provenance.')
    if calibration:
        para('Longitudinal histogram: '+json.dumps(calibration['long_histogram'],sort_keys=True))
        para('Lateral histogram: '+json.dumps(calibration['lat_histogram'],sort_keys=True))
        para('Joint agreement with split flags: '+fmt(calibration['split_joint_agreement']))
        para(f"Review examples: {calibration['review_examples']}; status {calibration['status']}")
        para('Owen reviewed all 30 examples on November 10, 2026: 30/30 longitudinal and 30/30 lateral judgments were yes. His original sheet remains unchanged. Adeniyi supplied judgments and a comparison document covering the same 30 clips. The second reading is documented below with its assistance and independence limits. Owen subsequently reported reconciliation complete for the original0.5m source, with final retained thresholds recorded.')
        para('Split-flag mapping: '+json.dumps(calibration.get('split_flag_mapping',{})))
        if 'turn_only_joint_agreement' in calibration:
            para('Using TURN only for the lateral comparison: joint agreement '+fmt(calibration['turn_only_joint_agreement']))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,1,figsize=(10,5))
        for ax,key,label in zip(axes,['long_histogram','lat_histogram'],['Longitudinal','Lateral']):
            values=calibration[key];bars=ax.bar(list(values),list(values.values()),color='#356a91')
            ax.bar_label(bars,padding=2);ax.set(ylabel='Clips',title=label+' provisional labels')
            ax.tick_params(axis='x',labelsize=8,rotation=20);ax.margins(y=.18)
        fig.tight_layout();path=assets/'class_histogram.png';fig.savefig(path,dpi=170);plt.close(fig)
        story.append(Image(str(path),width=500,height=250));story.append(Spacer(1,8))
    if review_comparison:
        para('Second review and comparison with Owen', 'Heading2')
        para('Adeniyi Onaolapo supplied a 30-example review dated November 10, 2026. His document calls the judgments AI readings and says he saw the first four Owen rows before examining the figures. The remaining Owen rows were read after his review. Record this as a supplied AI-assisted reading with limited independence, not a completed second independent human validation.')
        rows=[['Dimension','Owen yes','Adeniyi yes','Adeniyi no','Adeniyi uncertain']]
        for key,label in [('long','Longitudinal'),('lat','Lateral')]:
            item=review_comparison['adeniyi'][key]
            rows.append([label,30,item['yes'],item['no'],item['uncertain']])
        table(rows,[120,80,100,90,110])
        para('Across 60 dimension judgments: 35 match Owen’s yes, 9 clearly disagree, and 16 are uncertain. Ten of the 30 clips match on both dimensions. The table preserves original uncertainty, not errors. Owen’s later reconciliation resolves all25 non-yes field judgments under the retained geometric rules. These are correctness judgments against provisional labels, not independently supplied replacement intent labels; no intent-label kappa or extractor accuracy is claimed. Five examples per group were selected deliberately, so these proportions do not estimate accuracy over all 1300 clips.')
        para('Original disagreements resolved under geometric rules', 'Heading2')
        rows=[['Clip','Dimension','Adeniyi’s reason']]
        for item in review_comparison['all_comparisons']:
            if 'no' in (item['adeniyi_long'],item['adeniyi_lat']):
                dimensions=', '.join(label for field,label in [('adeniyi_long','Longitudinal'),('adeniyi_lat','Lateral')] if item[field]=='no')
                rows.append([item['clip_id'][:8],dimensions,item['reason_from_document']])
        table(rows,[70,100,330])
        para('The clear no judgments concern gradual slowing labeled MAINTAIN, small drifts labeled NUDGE, a highway speed increase labeled ACCELERATE, and a gentle bend labeled UNKNOWN. Other uncertain cases concern starting from rest, curves versus turns and lane changes, and limited scene visibility. A single frame and geometric plots cannot establish driver intent.')
        para('Final decisions and semantic limitations', 'Heading2')
        table([['Proposal','Current disposition'],
               ['Raise minimum nudge peak from0.5m to1.0m','Not adopted in final co-owner decision. The earlier1.0m run remains a comparison; canonical minimum is0.5m.'],
               ['Relative acceleration cutoff, max(1m/s,10% of current speed)','Diagnostic only; no change to the frozen extractor.'],
               ['Treat gentle curves as KEEP instead of UNKNOWN; distinguish curves from turns','New semantic rules requiring agreement and fresh validation.'],
               ['All14 final threshold parameters','Retained at original values. Final CSV records Owen, Adeniyi and November11.']],[240,260])
        para('STOP means at least1s below0.5m/s anywhere in the future, including vehicles that later move. The0.5s deceleration windows spaced2s apart can miss gradual slowing. The archived1.0m comparison made sub1m former nudges UNKNOWN rather than KEEP. The final0.5m rule restores those NUDGE labels; KEEP still requires peak offset below0.5m.')
        para('Original files remain unchanged in submission/week4/student-d/adeniyi-review. All30 judgments were repaired from damaged CSV quoting and checked against the DOCX. Working reasons and attributed name/date come from that document. The original CSV hash is stale; no final labels were invented.')
    if review_diagnostics:
        para('Saved-future diagnostics for review concerns', 'Heading2')
        para('These source-review diagnostics use the0.5m extractor, which again matches the canonical finalized version. The descriptive counts use recorded speeds and separate dev/test clips. Test futures are used only for the assigned extractor validation, without threshold tuning or model test evaluation.')
        rows=[['Diagnostic flag','Dev /300','Test /1000','All /1300','Review /30']]
        for key,label in [('nudge_peak_below_1m','NUDGE with peak0.5m to below1m'),
                          ('maintain_with_net_speed_drop_at_least_2mps','MAINTAIN with net speed drop at least2m/s'),
                          ('accelerate_below_proposed_relative_cutoff','ACCELERATE below/equal proposed relative cutoff'),
                          ('turn_with_initial_speed_above_12mps','TURN with initial speed above12m/s'),
                          ('stop_with_final_speed_at_least_half_mps','STOP with final speed at least0.5m/s')]:
            rows.append([label,*[review_diagnostics['cohorts'][name][key] for name in ['dev','test','all_exported','reviewed_30']]])
        table(rows,[260,60,60,60,60])
        para('162/306 NUDGE labels fall below1m. Flags overlap and do not establish errors or distinguish curves from turns. The co-owners retain the0.5m rule; small-drift concerns are documented limitations. Alternative semantic rules remain unadopted. No GPU run occurred. Historical per-clip diagnostics are preserved.')
    if not review_comparison:
        para('Limitations: provisional geometric labels require two independent human reviews and documented threshold decisions.')
    review_pages(review_main,'Extractor review examples: 12 in main text')
    if review_main:story.append(PageBreak())
    para('Student E: Rohit, perturbations and report','Heading1')
    para('Source: perturb/perturb.py, sampling/perturb_adapter.py and eval/week4_perturbation.py, PR11. The real-image grid verifies the input boundary. Validated paired comparisons are listed below when available. All runs use Alpamayo 1.5, K=8, T=0.8, graphs off and the fixed 20-dev-clip list.')
    image(evidence/'input-probe/model_boundary_grid.png')
    para('Real front-wide input near t0. Conditions are clean, Gaussian noise L2, darkening L2, and constant-depth fog L2. Images are captured at the loader/model boundary.')
    if probe:para(f"Clip {probe['clip_id']}; camera {probe['grid_camera_index']}; actual frame timestamp {probe['grid_frame_timestamp_us']} microseconds; prediction origin 5,100,000 microseconds.")
    rows=[['Condition','Clips','Mean prediction deviation (m)','Majority-intent change']]
    for name in ('gaussian_noise','darkening','fog'):
        latest=saved_diagnostics.get('perturbations',{}).get(name) if saved_diagnostics else None
        if name=='fog' and fog_repeat_summary:latest=fog_repeat_summary
        if latest:
            expected_count=18 if name=='fog' and not fog_repeat_summary else 20
            if latest['clips']!=expected_count or latest['requested_clips']!=20:
                raise ValueError('Unexpected latest perturbation coverage')
            rate=latest['majority_change_rate']
            rows.append([name,str(latest['clips'])+(' subset' if name=='fog' and latest['clips']<20 else ''),fmt(latest['mean_xy_deviation_m']),
                         'n/a (no comparable majorities)' if rate is None else f"{latest['majority_changed_clips']}/{latest['majority_comparable_clips']} ({100*rate:.2f}%); {latest['majority_tied_clips']} tied"])
            continue
        result=read(evidence/(name+'_summary.json'))
        validation=perturbation_validation.get('conditions',{}).get(name,{})
        excluded=validation.get('paired_status')=='EXCLUDED_RECOVERED_SLOTS'
        if excluded and result:raise ValueError('Recovered slots cannot enter the requested paired report')
        if excluded:
            rows.append([name,'20 raw','Excluded','Excluded']);continue
        if result and result['clips']!=20:raise ValueError('Perturbation report requires all 20 selected dev clips')
        rows.append([name,'Pending' if result is None else result['clips'],
                     'Pending' if result is None else fmt(result['mean_xy_deviation_m']),
                     'Pending' if result is None else ('n/a (0 comparable)' if result['majority_change_rate'] is None else f"{result['majority_changed_clips']}/{result['majority_comparable_clips']} ({100*result['majority_change_rate']:.2f}%)")])
    table(rows,[120,55,175,150])
    if fog_repeat_summary:
        para('The table uses the same preserved Isaac parser for every condition. Noise and darkening retain the original 20-clip seed42 pairs. Fog now uses all20 fresh seed43 clean/fog pairs from the predeclared repeat. The earlier seed42 18-clip subset remains archived separately; no individual old sample was replaced with a new one.')
    elif saved_diagnostics and 'fog' in saved_diagnostics['perturbations']:
        fog=saved_diagnostics['perturbations']['fog']
        para('The updated table uses the same latest Isaac parser for all conditions. Noise and darkening retain all 20 clips. Fog is a separate 18-clip untouched subset: both affected clips and all their clean/fog samples are excluded. Excluded IDs: '+', '.join(fog['excluded_clip_ids'])+'. The original 20-clip fog result remains incomplete, and recovered samples remain archived without entering this comparison.')
        para('Historical noise/darkening comparisons retain their original parser and hashes in the source package. Changed majority denominators reflect the new parser; these historical prediction deviations are unchanged.')
    elif perturbation_validation.get('conditions',{}).get('fog',{}).get('paired_status')=='EXCLUDED_RECOVERED_SLOTS':
        para('Fog is excluded from the requested paired comparison: two empty-reasoning slots in two clips required two recovery calls. All raw outputs, malformed-slot records and retry metrics are preserved. No smaller experiment or substitute result is reported.')
    if fog_repeat:
        para('Fresh clean/fog repeat, seed 43', 'Heading2')
        para(f"Rohit ran one predeclared repeat on the same 20 dev clips: Alpamayo 1.5, K=8, T=0.8, top-p=0.98, severity 2 fog, base seed 43 in both clean and fog arms. The original outputs are preserved. Automatic K8 slot recovery was disabled; no failed clip or sample was selectively retried. Job {fog_repeat['job_id']} used {fog_repeat['gpu_seconds']/3600:.4f} allocated GPU-hours.")
        if fog_repeat.get('startup_failure_gpu_seconds'):
            para(f"An earlier environment-only launch produced zero samples and used {fog_repeat['startup_failure_gpu_seconds']} GPU-seconds. Its offline-mode failure and logs are preserved; this time is included in the allocation total.")
        table([['Arm','Valid /20','Failed clips'],['Clean',fog_repeat['conditions']['clean']['successful_clips'],fog_repeat['conditions']['clean']['failures']],['Fog',fog_repeat['conditions']['fog']['successful_clips'],fog_repeat['conditions']['fog']['failures']]],[180,160,160])
        if fog_repeat_summary:
            result=fog_repeat_summary
            if result['clips']!=20:raise ValueError('Full fog repeat requires all20 paired clips')
            para(f"Full 20-clip repeat: mean prediction deviation {result['mean_xy_deviation_m']:.5f}m. Majority-intent changes: {result['majority_changed_clips']}/{result['majority_comparable_clips']}; {20-result['majority_comparable_clips']} clips have a majority tie in at least one arm. The same preserved Isaac parser is used. This is a separate seed43 repeat, not a replacement of individual seed42 samples.")
        else:
            para('This attempt did not provide all20 untouched pairs, so no full20-clip metric is claimed. Native failures and malformed-slot records are preserved. The seed42 18-clip subset above remains separate; no further seed search or replacement was performed.')
    para('Deviation measures clean-corrupt prediction differences, not ground-truth error. Majority ties are excluded; denominators are shown. Parser validation is pending.')
    para('Answers to the Week 4 decision questions','Heading1')
    para('Checks (a) and (b) require complete matching Alpamayo 1.5 K16 results at all three temperatures and a valid saved K1 baseline. Check (c) requires independently labeled 150-text scores. Missing evidence is not a failed numerical threshold, and no go/no-go conclusion is declared from partial outputs.')
    para('Paper draft: confirmed contributions and method','Heading1')
    para('Working title: CoRS, training-free selection of driving trajectories using reasoning-action agreement','Heading2')
    para('Driving vision-language-action models generate a textual explanation together with a future trajectory. We study whether agreement between these outputs can guide selection among samples from a frozen model. Comparing supervised-only Alpamayo 1 with RL post-trained Alpamayo 1.5 asks whether post-training changes disagreement and the value of selection. The following contributions define the study; their empirical validation is reported separately.')
    contributions=[
      'C1: A reasoning-action agreement metric: a text-to-intent parser and a trajectory-to-intent extractor sharing one schema, to be validated on a human-labeled set planned for release.',
      'C2: CoRS, a training-free test-time selector that uses agreement-weighted intent consensus and medoid selection among K samples of a frozen driving VLA.',
      'C3: A CoRS confidence score intended to predict trajectory failures, to be evaluated with risk-coverage curves and the saved K=1 fallback. Its conservativeness is not assumed.',
      'C4: Planned analysis on two models (supervised-only Alpamayo 1 vs. RL-trained Alpamayo 1.5): scaling with K, the gap to the oracle, a collision proxy, and robustness under sensor perturbations.']
    for text in contributions:para(text)
    para('These are the confirmed research contributions being tested, not a declaration that their empirical validation is complete.')
    para('V0 uses all trajectories, V1 uses the largest parsed-intent group, and V2 uses agreement-weighted votes. Deterministic ties use the lowest sample ID. Specified text fields F exclude UNSPECIFIED and UNKNOWN; empty F receives neutral agreement 0.5. Exact field matches receive 1. STOP/DECELERATE, same-direction NUDGE/LANE_CHANGE, and LANE_CHANGE/TURN receive 0.5; other mismatches receive 0.')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    equations=[r'$a(r_i,\tau_i)=\frac{1}{|F_i|}\sum_{f\in F_i}m(p_i^f,e_i^f)$',
               r'$s_z=\frac{1}{K}\sum_{i\in G_z}a(r_i,\tau_i),\quad z^*=\mathrm{argmax}_z\ s_z$',
               r'$d(\tau_i,\tau_j)=\frac{1}{64}\sum_{t=1}^{64}\|\tau_i^{xy}(t)-\tau_j^{xy}(t)\|_2$',
               r'$i^*=\mathrm{argmin}_{i\in G_{z^*}}\frac{1}{|G_{z^*}|}\sum_{j\in G_{z^*}}d(\tau_i,\tau_j)$',
               r'$q=s_{z^*}\,u,\qquad u=1\ \mathrm{initially}$']
    for i,equation in enumerate(equations):
        fig=plt.figure(figsize=(9,.65));fig.text(.01,.4,equation,fontsize=14);fig.canvas.draw()
        path=assets/f'equation{i}.png';fig.savefig(path,dpi=170,bbox_inches='tight',pad_inches=.05);plt.close(fig)
        from PIL import Image as PILImage
        with PILImage.open(path) as picture:w,h=picture.size
        width=min(460,w*72/170)
        story.append(Image(str(path),width=width,height=width*h/w));story.append(Spacer(1,5))
    para('Low-confidence fallback uses the saved K=1 prediction. Available complete configurations report empirical behavior above; remaining configurations are pending. Confidence operating thresholds remain dev proposals until frozen.')
    para('Experimental setup: 300 dev and 1,000 test clips; pinned PhysicalAI-AV; supervised-only Alpamayo 1 and RL post-trained Alpamayo 1.5; the requested K/temperature sweep; ADE/FDE, paired bootstrap intervals, diversity, collision proxy and sensor perturbation comparisons.')
    para('Limitations: confidence operating points and model settings require dev freezing before test evaluation; the fallback has no safety guarantee.')
    para('Related work carried forward','Heading1')
    para('The 15-paper comparison below preserves the Week 3 primary-source review, checked October 25,2026. Release columns are historical; the November7 DriveVer and Pinocchio rechecks are reported separately. NF means not found in the inspected sources, not proof of non-release. These classifications do not establish CoRS novelty or performance.')
    paper=Path('eval/reports/week3/paper_draft.tex')
    tex=paper.read_text().split('\\endhead',1)[1].split('\\end{longtable}',1)[0]
    tex=tex.replace('\\bottomrule','').replace('\\endfoot','')
    related=[]
    for row in re.split(r'\\\\\s*',tex):
        cells=row.strip().split('&')
        if len(cells)!=6:continue
        related.append([' '.join(re.sub(r'\\cite\{[^}]+\}','',c).replace('~',' ').replace('--','-').split()) for c in cells])
    if len(related)!=15:raise ValueError('Expected all15 carried-forward papers')
    table([['Paper','Reasoning','Test time','Training free','Driving','Code and weights'],*related],[90,80,75,80,50,125])
    sources[str(paper)]=hashlib.sha256(paper.read_bytes()).hexdigest()
    references=Path('eval/reports/week3/references.tex')
    for chunk in re.split(r'\\bibitem\{',references.read_text())[1:16]:
        key,body=chunk.split('}',1)
        body=re.sub(r'\\(?:emph|url)\{([^}]+)\}',r'\1',body).replace('\\,',' ').replace('\\%','%').replace("\\'e",'é')
        para(key+': '+' '.join(body.split()))
    sources[str(references)]=hashlib.sha256(references.read_bytes()).hexdigest()
    para('Blockers and remaining work','Heading1')
    para('November11 completion audit: upstream Alpamayo1.5 remains at36aeb4c, the revision used in the earlier direct-API failure reproduction. The saved K1 and three K16 attempts still have1,3,13 and46 empty-reasoning failures. Repeating the three K16 sweeps has an observed successful-work baseline of2.15GPU-hours before startup and failures; only1.15hours remain under the existing allocation cap. No new inference was launched. A changed model or decoding protocol needs a separate documented experiment; filling missing outputs does not complete the original comparisons.')
    para('The team contacted Pedram about handling invalid Alpamayo 1.5 outputs. No response had been received as of November 11, 2026, so failure-handling guidance and the full-dev go/no-go checks remain pending. Confirm held-out eligibility and parser freeze for the completed paired review, record any required joint reconciliation, verify collision validity, and obtain teammate report approval. No additional GPU allocation is planned. The frozen failure definition and historical experiment revisions remain preserved.' if paired_review else 'Resolve failed and recovered configurations with the instructor before planning any rerun. No additional GPU allocation is planned. Obtain independent text labels and trajectory reviews, verify collision sanity, retain the frozen failure definition and resolve temperature selection, and obtain teammate approval of PR #11. Report new actual measurements with their producing source revisions.')
    para('Baseline watch, November 11: '+baseline_recheck['drivever']+' '+baseline_recheck['pinocchio']+' Neither baseline was installed or evaluated.') if baseline_recheck else para('Baseline watch: DriveVer author paper checked November 7; no runnable release link located there. Pinocchio author page remained inaccessible through the reader, so current availability is unresolved.')
    para('Schedule and access questions: the email deadline is November 11,2026, while its prototype target says November 12. Treat November 11 as the report deadline and request clarification. Keep the repository private; instructor collaborator access and other teammates GPU allocations still need confirmation.')
    para('Plan for next week','Heading1')
    para('Resolve the model-format failures and collision alignment questions, complete independent text/extractor reviews, rerun affected evaluation after documented threshold decisions, review the three go/no-go checks with the instructor, and freeze settings before any test performance evaluation. Complete teammate review before merging PR11.')
    para('Appendix: sources and execution records','Heading1')
    para('Dataset pin: 71c92e95a7b02b4febfd8c87dd38989bbec757ef. Requirements: instructor email, VLA Project - Week 4, November 4, 2026. Team code: https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/pull/11. Baseline records: https://arxiv.org/abs/2607.00399 and https://mjf-su.github.io/pinocchio/.')
    for key,label in [('model1/k1_t06.run.json','Alpamayo 1'),('model15/k1_t06.run.json','Alpamayo 1.5')]:
        record=run_records.get(key)
        if record:para(label+' checkpoint revision: '+record['model_revision_resolved']+'. Upstream Python fingerprint: '+record['upstream_python_source_sha256']+'.')
    if run_records:
        para('Sampling Python fingerprint: '+next(iter(run_records.values()))['sampling_python_source_sha256']+'.')
    if batch_freeze:
        para('Annotation candidate (team confirmation pending): '+batch_freeze['parser_freeze']['parser_sha256']+'. Guidelines: '+batch_freeze['parser_freeze']['guidelines_sha256']+'.')
        if batch_freeze.get('existing_experiment_parser'):para('Unchanged experiment parser: '+batch_freeze['existing_experiment_parser']['parser_sha256']+'.')
    story.append(PageBreak());para('Appendix: source hashes','Heading1')
    para('Code and result-input hashes follow. Full artifact and per-image hashes are preserved in submission/week4/MANIFEST.json.')
    small=styles['BodyText'].clone('Source hashes');small.fontSize=7;small.leading=9;small.spaceBefore=0;small.spaceAfter=0
    for name,digest in sorted(sources.items()):
        if name.endswith('.png'):continue
        story.append(Paragraph(escape(f'{name}: SHA256 {digest}'),small))
    if review_comparison:
        story.append(PageBreak());para('Appendix: all 30 review comparisons', 'Heading1')
        para('Owen marked both dimensions yes for every clip. Y=yes, N=no, U=uncertain. Adeniyi’s second reading has the assistance and independence limits described in Student D. These are original pre-reconciliation judgments. Owen’s later25-row record retains the original labels as correct under the geometric rules.')
        table([['No. / clip','Provisional long / lat','Adeniyi long','Adeniyi lat']]+[[str(r['clip_number'])+' / '+r['clip_id'][:8],r['provisional_long']+' / '+r['provisional_lat'],{'yes':'Y','no':'N','uncertain':'U'}[r['adeniyi_long']],{'yes':'Y','no':'N','uncertain':'U'}[r['adeniyi_lat']]] for r in review_comparison['all_comparisons']],[95,235,85,85])
    review_pages(review_appendix,'Appendix: 18 extractor review examples')
    output.parent.mkdir(parents=True,exist_ok=True)
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.drawString(48,30,'Project 5 | Week 4 | Draft evidence report')
        canvas.drawRightString(564,30,str(doc.page))
    SimpleDocTemplate(str(output),pagesize=letter,leftMargin=48,rightMargin=48,topMargin=48,bottomMargin=48).build(story,onFirstPage=footer,onLaterPages=footer)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();build(args.evidence_dir,args.output)
