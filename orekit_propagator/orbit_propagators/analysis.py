"""Парные сравнения, подписанные RTN, квантили с равным весом пар и русские отчёты."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .provenance import atomic_json,file_sha256,fingerprint
from .runner import read_parts
from .planning import DSGP4_SCENARIO, pilot_directory, report_directory, archive_directory
from ._lm import FIT_PROTOCOL
from .plotting import COLORS, STYLE, plot_error_growth, save_figure, set_error_scale

SIGNED_METRICS = dict(radial_error_m='Δr_R, м',
    along_track_error_m='Δr_T, м',cross_track_error_m='Δr_N, м',
    speed_difference_m_s='‖v_прогноз‖ − ‖v_VCM‖, м/с')
MAGNITUDE_METRICS = dict(abs_radial_error_m='|Δr_R|, м',
    abs_along_track_error_m='|Δr_T|, м',abs_cross_track_error_m='|Δr_N|, м',
    position_error_m='‖Δr‖, м',velocity_error_m_s='‖Δv‖, м/с')
METRIC_GROUPS = (('Знаковые невязки',SIGNED_METRICS),('Модули невязок',MAGNITUDE_METRICS))
METRICS = {**SIGNED_METRICS,**MAGNITUDE_METRICS}


def residuals(frame: pd.DataFrame) -> pd.DataFrame:
    """Прогноз минус конечный VCM; R=r/|r|, N=(r×v)/|r×v|, T=N×R."""
    frame=frame.loc[frame.status.eq('ok')].copy()
    p=frame[[f'predicted_{j}_si' for j in range(6)]].to_numpy(float)
    ref=frame[[f'reference_{j}_si' for j in range(6)]].to_numpy(float)
    if not np.isfinite(p).all() or not np.isfinite(ref).all():
        raise ValueError('Nonfinite successful states')
    r=ref[:,:3];v=ref[:,3:];dr=p[:,:3]-r;dv=p[:,3:]-v
    radial=r/np.linalg.norm(r,axis=1)[:,None]
    cross=np.cross(r,v);cross/=np.linalg.norm(cross,axis=1)[:,None]
    along=np.cross(cross,radial)
    frame['position_error_m']=np.linalg.norm(dr,axis=1)
    for name,basis in [('radial_error_m',radial),('along_track_error_m',along),('cross_track_error_m',cross)]:
        frame[name]=np.einsum('ij,ij->i',dr,basis)
        # Take absolute values per pair, before computing quantiles or matching
        # scenario effects; abs(quantile(e)) is not quantile(abs(e)).
        frame[f'abs_{name}']=np.abs(frame[name])
    frame['velocity_error_m_s']=np.linalg.norm(dv,axis=1)
    frame['speed_difference_m_s']=np.linalg.norm(p[:,3:],axis=1)-np.linalg.norm(v,axis=1)
    return frame


def bin_indices(horizon_s: np.ndarray, edges: list[float]) -> np.ndarray:
    """(a,b] интервалы: ровно 0.25 ч принадлежит первому, 72 ч — последнему."""
    h=np.asarray(horizon_s,dtype=float)/3600.
    if np.any(~np.isfinite(h)) or np.any(h<=0) or np.any(h>edges[-1]):
        raise ValueError('Horizon outside (0,72] hours')
    return np.searchsorted(np.asarray(edges[1:]),h,side='left')


def summarize(models: dict[str,pd.DataFrame], edges: list[float]) -> pd.DataFrame:
    """MAE здесь median(|e|); P95=quantile(|e|,.95); RMSE=sqrt(mean(e²))."""
    rows=[]
    for name,frame in models.items():
        bins=bin_indices(frame.horizon_s.to_numpy(),edges)
        for index in [-1,*range(len(edges)-1)]:
            group=frame if index==-1 else frame.loc[bins==index]
            for metric in METRICS:
                x=group[metric].to_numpy(float)
                stats={key:np.nan for key in ['p5','p25','median','p75','p95','median_absolute_error','p95_absolute_error','rmse','bias']}
                if len(x):
                    stats.update(dict(zip(['p5','p25','median','p75','p95'],np.quantile(x,[.05,.25,.5,.75,.95]))))
                    stats.update(median_absolute_error=float(np.median(np.abs(x))),
                        p95_absolute_error=float(np.quantile(np.abs(x),.95)),
                        rmse=float(np.sqrt(np.mean(x*x))),bias=float(np.mean(x)))
                rows.append(dict(model=name,bin_index=index,
                    horizon_hours='all' if index==-1 else f'{edges[index]:g}–{edges[index+1]:g}',
                    metric=metric,pairs=len(group),satellites=group.norad_id.nunique(),**stats))
    return pd.DataFrame(rows)


def plot_distributions(models: dict[str,pd.DataFrame], cfg: dict, output: Path, *, changes: bool=False) -> list[Path]:
    """Ящики P25–P75, медиана, усы P5–P95; <10 пар — отдельные точки."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    output.mkdir(parents=True,exist_ok=True)
    paths=[];edges=cfg['horizon_edges_hours'];n=len(models);width=.75/max(n,1)
    for metric,label in METRICS.items():
        with plt.rc_context(STYLE):
            fig,ax=plt.subplots(figsize=(max(11,n*1.5),5.6),layout='constrained')
        values=np.concatenate([frame[metric].to_numpy(float) for frame in models.values()])
        description=set_error_scale(ax,metric,values,cfg,changes=changes)
        handles=[]
        counts=[frame.groupby(bin_indices(frame.horizon_s.to_numpy(),edges)).size() for frame in models.values()]
        shared_counts=all(count.equals(counts[0]) for count in counts)
        for j,(name,frame) in enumerate(models.items()):
            color=COLORS[j%len(COLORS)];bins=bin_indices(frame.horizon_s.to_numpy(),edges)
            handles.append(Patch(facecolor=color,label=f'{name}: {len(frame)} пар, {frame.norad_id.nunique()} КА'))
            for i in range(len(edges)-1):
                group=frame.loc[bins==i];x=group[metric].to_numpy(float)
                pos=i+(j-(n-1)/2)*width
                if not len(x):
                    continue
                if len(x)<cfg['small_group_points_below']:
                    ax.scatter(pos+np.linspace(-width*.2,width*.2,len(x)),x,s=16,color=color,alpha=.8,edgecolors='white',linewidths=.3,zorder=3)
                else:
                    q=np.quantile(x,[.05,.25,.5,.75,.95])
                    box=dict(whislo=q[0],q1=q[1],med=q[2],q3=q[3],whishi=q[4],fliers=[])
                    ax.bxp([box],positions=[pos],widths=width*.85,showfliers=False,patch_artist=True,
                           boxprops=dict(facecolor=color,edgecolor=color,alpha=.65,linewidth=.9),
                           whiskerprops=dict(color=color,linewidth=.8),capprops=dict(color=color,linewidth=.8),
                           medianprops=dict(color='#222222',linewidth=1.3))
                count_label=f'{len(group)} / {group.norad_id.nunique()}'
                resolution_column=f'numerically_unresolved_{metric}'
                if changes and resolution_column in group:
                    flags=group[resolution_column]
                    count_label+=f'; НЧ {int(flags.fillna(False).sum())}/{int(flags.notna().sum())}'
                if changes or not shared_counts:
                    ax.text(pos,1.02,count_label,rotation=90,
                            transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=7)
                elif j==0:
                    ax.text(i,1.02,f'n={len(group)}',transform=ax.get_xaxis_transform(),
                            ha='center',va='bottom',fontsize=8,color='#505050')
        ax.set_xticks(range(len(edges)-1),[f'{a:g}–{b:g}' for a,b in zip(edges[:-1],edges[1:])])
        ax.set_xlabel('Горизонт прогноза, ч; над группами: '+('число пар' if shared_counts and not changes else 'число пар / число КА')
                      + ('; НЧ — численно неразрешённые / проверенные' if changes else ''))
        ax.set_ylabel(('Изменение ' if changes else '')+label)
        fig.legend(handles=handles, loc='outside lower center', ncol=min(4, n),
                   fontsize=8, frameon=False)
        fig.suptitle('Ящик P25–P75; медиана; усы P5–P95 · '+description,fontsize=11)
        target=output/f'{metric}.png'
        with plt.rc_context(STYLE):
            save_figure(fig,target)
        plt.close(fig);paths.append(target)
    return paths


def matched_models(models: dict[str,pd.DataFrame]) -> tuple[dict[str,pd.DataFrame],list[str]]:
    """Точное пересечение успешных идентичных пар; проверить оба исходных вектора."""
    if not models or any(f.empty for f in models.values()):
        return {},[]
    common=set.intersection(*(set(f.loc[f.status.eq('ok'),'pair_id']) for f in models.values()))
    ids=sorted(common)
    matched={name:frame.set_index('pair_id').loc[ids].reset_index() for name,frame in models.items()}
    first=next(iter(matched.values()))
    columns=['start_id','norad_id','segment_id','initial_observation_id','reference_observation_id','horizon_s',
             *[f'{side}_{j}_si' for side in ['initial','reference'] for j in range(6)]]
    for frame in matched.values():
        if not frame[columns].equals(first[columns]):
            raise ValueError('Matched pairs differ in identities, epochs or input/reference states')
    return {name:residuals(frame) for name,frame in matched.items()},ids


def paired_effects(full: pd.DataFrame, scenario: pd.DataFrame, name: str,
                   sensitivity: pd.DataFrame | None, edges: list[float], *, sample: str = '10') -> pd.DataFrame:
    matched,_=matched_models({'full':full,name:scenario})
    if not matched:
        return pd.DataFrame()
    a,b=matched['full'],matched[name];result=b[['pair_id','norad_id','horizon_s']].copy()
    result['scenario']=name
    for metric in METRICS:
        result[f'change_{metric}']=b[metric].to_numpy()-a[metric].to_numpy()
    bins=bin_indices(result.horizon_s.to_numpy(),edges)
    for kind,metric in [('position','position_error_m'),('velocity','velocity_error_m_s')]:
        col='position_sensitivity_m' if kind=='position' else 'velocity_sensitivity_m_s'
        bound=np.full(len(result),np.nan)
        if sensitivity is not None:
            s=sensitivity.loc[sensitivity['sample'].astype(str).eq(sample)].copy()
            s['bin_index']=bin_indices(s.horizon_s.to_numpy(),edges)
            for i in range(len(edges)-1):
                maxima=s.loc[s.bin_index.eq(i)].groupby('scenario')[col].max()
                if 'full' in maxima and name in maxima:
                    bound[bins==i]=maxima['full']+maxima[name]
        result[f'{kind}_numerical_sensitivity_bound']=bound
        unresolved=pd.array([pd.NA]*len(result),dtype='boolean')
        known=np.isfinite(bound)
        unresolved[known]=np.abs(result.loc[known,f'change_{metric}'].to_numpy())<=bound[known]
        result[f'{kind}_numerically_unresolved']=unresolved
    for metric in METRICS:
        kind='velocity' if metric in ['velocity_error_m_s','speed_difference_m_s'] else 'position'
        bound=result[f'{kind}_numerical_sensitivity_bound'].to_numpy()
        known=np.isfinite(bound)
        flags=pd.array([pd.NA]*len(result),dtype='boolean')
        flags[known]=np.abs(result.loc[known,f'change_{metric}'].to_numpy())<=bound[known]
        result[f'numerically_unresolved_{metric}']=flags
    return result


def build_reports(cfg: dict, root: Path, *, sample: str | None = None,
                  studies: tuple[str, ...] = ('comparison', 'ablation')) -> None:
    """Читать завершённые части; явно отличать неполные серии от научного результата."""
    pilot=pilot_directory(root,sample) if sample else root/'pilot'
    sensitivity_path=pilot/'accepted_sensitivity.csv'
    sensitivity=pd.read_csv(sensitivity_path,dtype={'sample':str}) if sensitivity_path.exists() else None
    scoped_sample=sample
    for study in studies:
        study_sensitivity=sensitivity
        gravity_sensitivity=pilot/'gravity'/'accepted_sensitivity.csv'
        if study=='ablation' and gravity_sensitivity.exists():
            gravity_table=pd.read_csv(gravity_sensitivity,dtype={'sample':str})
            study_sensitivity=pd.concat([sensitivity,gravity_table],ignore_index=True)
        sample=scoped_sample or cfg[study].get('sample','100' if study=='comparison' else '10')
        output=report_directory(root,study,scoped_sample)
        previous_analysis=output/'analysis_manifest.json'
        if study=='comparison' and previous_analysis.exists():
            old=json.loads(previous_analysis.read_text('utf-8'))
            if old.get('dsgp4_fit_protocol')!=FIT_PROTOCOL:
                archive_directory(output,'before_equinoctial_fit')
        output.mkdir(parents=True,exist_ok=True)
        specs={'Orekit':root/f'validation_{sample}/orekit/full','dSGP4':root/f'validation_{sample}/dsgp4/{DSGP4_SCENARIO}'} if study=='comparison' else {
            name:root/f'validation_{sample}/orekit/{name}' for name in cfg['ablation']['scenarios']}
        models={};coverage=[];sources={};complete=True
        planned=pd.read_parquet(root/f'plans/validation_{sample}/pairs.parquet')
        for name,path in specs.items():
            if not (path/'manifest.json').exists():
                complete=False
                coverage.append(dict(model=name,status='not_started',completed_pairs=0,successful_pairs=0,excluded_pairs=0,pending_pairs=len(planned)))
                continue
            manifest=json.loads((path/'manifest.json').read_text('utf-8'))
            if fingerprint(manifest['configuration'])!=manifest['fingerprint']:
                raise ValueError('Result manifest fingerprint mismatch')
            if name=='dSGP4' and manifest['configuration'].get('inputs',{}).get('dsgp4_model',{}).get('protocol')!=FIT_PROTOCOL:
                complete=False
                coverage.append(dict(model=name,status='requires_recalculation',completed_pairs=0,
                    successful_pairs=0,excluded_pairs=0,pending_pairs=len(planned)))
                continue
            if manifest['configuration']['frame']!='EME2000' or manifest['configuration']['units']!={'position':'m','velocity':'m/s','relative_time':'s','epoch':'UTC POSIX'}:
                raise ValueError('Incompatible result units/frame')
            expected_starts=set(planned.start_id)
            frame,diagnostics=read_parts(path, list(expected_starts))
            if any(meta['fingerprint']!=manifest['fingerprint'] for meta in diagnostics):
                raise ValueError('Parts belong to a different result manifest')
            committed_starts={meta['start_id'] for meta in diagnostics}
            if len(committed_starts)!=len(diagnostics):
                raise ValueError('Duplicate checkpoint starts')
            expected_pairs=set(planned.pair_id)
            if planned.pair_id.duplicated().any():
                raise ValueError('Duplicate planned pairs')
            present_pairs=set(frame.pair_id) if not frame.empty else set()
            if not present_pairs.issubset(expected_pairs):
                raise ValueError('Results outside selected plan')
            model_complete=committed_starts==expected_starts and present_pairs==expected_pairs
            complete &= model_complete
            # status.json is a best-effort progress indicator. Only verified
            # committed parts establish coverage, even after a failed update.
            state='complete' if model_complete else 'partial'
            if not frame.empty:
                expected=planned.set_index('pair_id').loc[frame.pair_id]
                for column in ('start_id','reference_observation_id','horizon_s'):
                    if not np.array_equal(frame[column].to_numpy(),expected[column].to_numpy()):
                        raise ValueError(f'Checkpoint differs from selected plan: {column}')
                models[name]=frame
                frame.loc[frame.status.ne('ok')].to_csv(output/f'{name}_exclusions.csv',index=False)
                residuals(frame).to_parquet(output/f'{name}_residuals.parquet',index=False)
            sources[name]=dict(manifest_sha256=file_sha256(path/'manifest.json'),
                parts={meta['start_id']:meta['parquet_sha256'] for meta in diagnostics})
            success=int(frame.status.eq('ok').sum()) if not frame.empty else 0
            coverage.append(dict(model=name,status=state,completed_pairs=len(frame),
                                 successful_pairs=success,excluded_pairs=len(frame)-success,pending_pairs=len(planned)-len(frame)))
        pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
        all_available=len(models)==len(specs)
        matched,ids=matched_models(models) if all_available else ({},[])
        pd.DataFrame({'pair_id':ids}).to_csv(output/'matched_pair_ids.csv',index=False)
        if matched:
            summary=summarize(matched,cfg['horizon_edges_hours']);summary.to_csv(output/'summary.csv',index=False)
            if study=='comparison':
                plot_error_growth(summary,cfg,output/'error_growth.png')
            plot_distributions(matched,cfg,output/'figures')
            first=next(iter(matched.values()))
            composition=first.assign(bin_index=bin_indices(first.horizon_s.to_numpy(),cfg['horizon_edges_hours'])).groupby(['bin_index','norad_id']).size().rename('pairs').reset_index()
            composition.to_csv(output/'satellite_composition.csv',index=False)
        effects=[]
        if study=='ablation' and 'full' in models:
            for name,frame in models.items():
                if name!='full':
                    effect=paired_effects(models['full'],frame,name,study_sensitivity,cfg['horizon_edges_hours'],sample=sample)
                    if not effect.empty:
                        effects.append(effect)
            if effects:
                changes=pd.concat(effects,ignore_index=True)
                changes.to_parquet(output/'paired_changes.parquet',index=False)
                resolution=[]
                for name,g in changes.groupby('scenario'):
                    for metric in METRICS:
                        flags=g[f'numerically_unresolved_{metric}']
                        resolution.append(dict(scenario=name,metric=metric,pairs=len(g),
                            numerically_unresolved=int(flags.fillna(False).sum()),unknown=int(flags.isna().sum())))
                pd.DataFrame(resolution).to_csv(output/'numerical_resolution.csv',index=False)
                # The same definitions also summarize signed changes; retained as separate tables.
                effect_models={name:g.rename(columns={f'change_{m}':m for m in METRICS}) for name,g in changes.groupby('scenario')}
                summarize(effect_models,cfg['horizon_edges_hours']).to_csv(output/'paired_change_summary.csv',index=False)
                plot_distributions(effect_models,cfg,output/'paired_change_figures',changes=True)
        title='Сравнение Orekit и dSGP4' if study=='comparison' else 'Абляция сил Orekit'
        if cfg.get('run_scope')=='smoke':
            status='КОРОТКАЯ ПРОВЕРКА; НЕ ПОЛНЫЙ ЭКСПЕРИМЕНТ'
        else:
            status='СЕРИЯ ЗАВЕРШЕНА' if complete else 'СЕРИЯ НЕ ЗАВЕРШЕНА: доступные части не являются полным результатом'
        report=[f'# {title}',f'\n**{status}.**',f'\nВыборка validation_{sample}; план содержит {len(planned):,} пар. '
                f'Общее пересечение успешных пар всех моделей: {len(ids):,}.',
                '\n| Модель | Статус | Завершено пар | Успешно | Исключено | Ожидает |\n'
                '|---|---|---:|---:|---:|---:|\n'+'\n'.join(
                    '| '+ ' | '.join(str(row[k]) for k in ['model','status','completed_pairs','successful_pairs','excluded_pairs','pending_pairs'])+' |'
                    for row in coverage),
                '\n## Протокол и определения',
                '\nПервый VCM каждого полуоткрытого 24-часового интервала от начала пассивного участка; '
                'все последующие достижимые по исходному плану соседства VCM до 72 часов включительно. '
                'Ни пропуски, ни границы участков не соединяются. Один прогноз Orekit на старт и один эквинокциальный TRF-подбор dSGP4. '
                'Начальные BC/SRP и F10/F10A/Ap постоянны до конца прогноза. Будущие состояния используются только в оценке.',
                '\nVCM — опорные оценки орбиты, не независимая истина. Приняты J2000=EME2000, SI, UTC; '
                'EME2000↔TEME преобразуется полным PV-преобразованием Orekit. '
                'B* выбирается из последнего однозначного TLE с эпохой ≤ старту, возраст ≤120 ч; '
                'дата публикации TLE в зеркале отсутствует, поэтому историческая доступность не доказана.',
                '\nЗнак невязки: прогноз минус конечный VCM. RTN строится в конечном VCM: '
                'R=r/‖r‖, N=(r×v)/‖r×v‖, T=N×R. ‖Δv‖ и разность модулей скоростей — разные метрики.',
                '\nИнтервалы горизонта (a,b]: 0–0.25–0.5–1–2–4–8–16–32–72 ч. '
                'Каждая пара имеет одинаковый вес. Ящик P25–P75, медиана и усы P5–P95, '
                'для групп меньше 10 пар — точки; пустые интервалы пусты. Подписи показывают число пар и КА. '
                'Таблицы содержат median absolute error=median(|e|), P95(|e|), RMSE и среднюю подписанную невязку; '
                'для норм последняя величина является средним, а не знаковым смещением.',
                '\nПовторные прогнозы зависимы: один VCM может быть началом нескольких пар или общей конечной эпохой. '
                'Состав КА меняется с горизонтом; он сохранён в satellite_composition.csv. '
                'Доверительные интервалы и независимость наблюдений не предполагаются.',
                '\n## Численная проверка']
        if study=='comparison':
            report.append('\nТекущий dSGP4: полноточные элементы, эквинокциальный TRF, корректная эпоха UTC; '
                'начальные допуски ≤1 мм и ≤10⁻⁶ м/с проверяются независимым SGP4/WGS-84. '
                'Статус requires_recalculation означает, что сохранён прежний подбор с ошибкой времени: '
                'для текущего сравнения требуется повторный запуск dSGP4. Готовые результаты Orekit сохраняются.')
        conv=pilot/'convergence.json'
        short_check=root.parent/'check.json'
        if cfg.get('run_scope')=='smoke' and short_check.exists():
            c=json.loads(short_check.read_text('utf-8'))
            report.append('\nРезультат ограниченной проверки двух КА, не полного пилота:\n\n```json\n'
                          +json.dumps(c,ensure_ascii=False,indent=2)+'\n```')
            report.append('\nПеред основными сериями всё ещё требуется полный пилот первого старта каждого КА.')
        elif conv.exists():
            c=json.loads(conv.read_text('utf-8'))
            report.append('\n```json\n'+json.dumps(c,ensure_ascii=False,indent=2)+'\n```')
        else:
            report.append('\nПилот сходимости ещё не завершён; полная серия не допускается к запуску.')
        if study=='ablation':
            gravity_conv=pilot/'gravity'/'convergence.json'
            if gravity_conv.exists():
                c=json.loads(gravity_conv.read_text('utf-8'))
                report.append('\nПилот усечений EGM2008:\n\n```json\n'+json.dumps(c,ensure_ascii=False,indent=2)+'\n```')
            report.append('\nПарные изменения: ошибка сценария минус ошибка полной модели; положительное значение нормы означает ухудшение. '
                'Основные распределения используют общее пересечение всех сценариев. Таблицы paired_changes '
                'используют отдельное пересечение каждого сценария с полной моделью. '
                'Эффект обозначен как численно неразрешённый, если его модуль не превышает сумму максимальных '
                'пилотных чувствительностей полной модели и сценария в данном интервале. '
                'Отсутствие пилотных точек в интервале помечается неизвестным, а не нулевой погрешностью. '
                'Это эмпирическая оценка по пилоту, не строгая граница для всех стартов.')
            report.append('\nЭкспоненциальная атмосфера из прежнего ноутбука: ρ=1.225 exp(−h/8500) кг/м³, '
                'h — геодезическая высота над эллипсоидом Orekit [м]. Такая шкала высоты почти обнуляет плотность в LEO; '
                'это исходный контрольный вариант, не реалистичная термосферная модель.')
        report.append('\n## Файлы результатов\n\nСырые состояния и диагностика находятся в каталогах моделей; '
            'подписанные невязки — *_residuals.parquet; exclusions и coverage содержат исключения и незавершённое покрытие. '
            'summary.csv и paired_change_summary.csv — агрегаты. '
            'Манифесты фиксируют данные, код, среду и параметры; завершённые части проверяются по SHA-256 при возобновлении.')
        for group_title,metrics in METRIC_GROUPS:
            report.append(f'\n## {group_title}')
            for metric,label in metrics.items():
                figure=output/'figures'/f'{metric}.png'
                if figure.exists():
                    report.append(f'\n![{label}](figures/{metric}.png)')
        if study=='comparison' and matched:
            report.append('\n## Рост основной ошибки\n\nМедиана и центральные 50% (P25–P75) на одинаковых успешных парах. '
                'По умолчанию нормы ошибок показаны в логарифмической шкале; при наличии нулей используется symlog. '
                'Границы этого графика определяются центральными квантилями; P5–P95 сохранены на подробных графиках. '
                'Полосы показывают распределение пар, а не доверительный интервал.\n\n![Рост основной ошибки](error_growth.png)')
        (output/'report_ru.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
        atomic_json(output/'analysis_manifest.json',dict(status='complete' if complete else 'partial',sources=sources,
            dsgp4_fit_protocol=FIT_PROTOCOL if study=='comparison' else None,
            configuration=cfg,sample=sample,study=study,metric_order=list(METRICS),analysis_source_sha256=file_sha256(Path(__file__)),
            plotting_source_sha256=file_sha256(Path(__file__).with_name('plotting.py')),matched_pairs=len(ids)))
