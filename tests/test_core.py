"""Aggregated fast regression tests (split into cohesive modules)."""

from _core_support import *

from _core_CoreModelTests import CoreModelTests
from _core_CostModelTests import CostModelTests
from _core_StatisticsTests import StatisticsTests
from _core_StatisticsTests import ResultsAnalysisDiagnosticsTests
from _core_DesignPreparationTests_00 import DesignPreparationTests
from _core_DesignPreparationTests_01 import DesignPreparationTestsPart2
from _core_DesignPreparationTests_02 import DesignPreparationTestsPart3
from _core_DesignPreparationTests_03 import DesignPreparationTestsPart4
from _core_DesignPreparationTests_04 import DesignPreparationTestsPart5
from _core_DesignPreparationTests_05 import DesignPreparationTestsPart6
from _core_DesignPreparationTests_06 import DesignPreparationTestsPart7
from _core_DesignPreparationTests_base import _DesignPreparationTestsBase
from _core_DesignPreflightTests import DesignPreflightTests
from _core_RoutingTests import RoutingTests
from _core_ReproducibilityTests import ReproducibilityTests
from _core_RunAuditTests import RunAuditTests
from _core_NearDuplicateDataTests import NearDuplicateDataTests
from _core_DataPlanTests import DataPlanTests
from _core_DataMethodologyTests import DataMethodologyTests
from _core_DataMethodologyWiringTests import DataMethodologyWiringTests
from _core_DataProcessingWiringTests import (
    DataCardWiringTests,
    DataLineageWiringTests,
    DataManifestTests,
    DomainManifestWiringTests,
    ProgressiveCleaningWorkflowTests,
    ResplitSensitivityTests,
)
from _core_DocWeightingTests import DocWeightingTests, TestLedgerEnvironmentTests
from _core_ProcessTests import ProcessTests
from _core_PreregistrationTests import PreregistrationTests
from _core_AnalysisImprovementTests import (
    MetaAnalysisTests,
    CompareMetaAnalysisIntegrationTests,
)
from _core_AnalysisPlanCoverageTests import (
    AnalysisPlanCoverageTests,
    BlindingRoundTripTests,
    CliWiringTests,
    MetaAnalysisExtensionTests,
    NegativeControlTests,
    ReportIntegrationTests,
    SequentialAnalysisTests,
)
from _core_MethodologyExtensionTests import (
    CoverageDimensionTests,
    CurvePhenotypeTests,
    EffectCalibrationTests,
    MethodologyCliWiringTests,
    MethodologyReportIntegrationTests,
)
from _core_MultiverseAnalysisTests import (
    MultiverseCliWiringTests,
    MultiverseCoverageDimensionTests,
    MultiverseEstimatorTests,
    MultiverseOptionTests,
    MultiverseReportIntegrationTests,
    MultiverseVerdictTests,
)
from _core_SeedStabilityTests import (
    BootstrapAdequacyTests,
    SeedStabilityCliWiringTests,
    SeedStabilityCoverageDimensionTests,
    SeedStabilityOptionTests,
    SeedStabilityPredictionTests,
    SeedStabilityReportIntegrationTests,
    SeedStabilitySplitHalfTests,
    SeedStabilitySummaryTests,
)
from _core_BlindAnalysisTests import (
    ApplyBlindLabelsTests,
    BlindAnalysisPlanTests,
    BlindMappingLoadTests,
    BlindingStatusReportTests,
    UnblindAnalysisTests,
)
from _core_ResultAnalysisTests import (
    ComparisonAnalysisExtensionTests,
    CostEfficiencyTests,
    CrossMetricConsistencyTests,
    ExtrapolationRiskTests,
    HierarchicalMultiplicityTests,
    ParetoFrontierExtensionTests,
    ResultVerdictTests,
    RoutingSpecializationFdrTests,
    WindowSizeSensitivityTests,
)
from _core_SchemaTests import SchemaStructureTests, ExampleConsistencyTests
from _core_ArtifactManifestTests import ArtifactManifestTests
from _core_EnvironmentSnapshotTests import EnvironmentSnapshotTests
from _core_EdgeCaseRegressionTests_00 import EdgeCaseRegressionTests
from _core_EdgeCaseRegressionTests_01 import EdgeCaseRegressionTestsPart2
from _core_NumericalScaleTests import NumericalScaleTests
from _core_CurveMeanMetricTests import CurveMeanMetricTests
from _core_GroupClusterRegressionTests import GroupClusterRegressionTests
from _core_CleaningAblationTests import (
    CleaningAblationAnalysisTests,
    CleaningAblationArmTests,
    CleaningAblationCliErrorTests,
    CleaningAblationCliWiringTests,
    CleaningAblationFactorKeysTests,
    CleaningAblationPlanTests,
    CleaningDeletionRecordTests,
    HolmAdjustTests,
    StripSweepArgsExtraFlagsTests,
)
from _core_EvaluationDesignTests import (
    EvaluationDesignCliWiringTests,
    EvaluationDesignPlannerTests,
    EvaluationDesignPreregistrationCheckTests,
    EvaluationDesignRealizedAuditTests,
    EvaluationDesignSchemaTests,
)
from _core_TimeToQualityTests import (
    TimeToQualityAggregateIntegrationTests,
    TimeToQualityCliWiringTests,
    TimeToQualityCoverageDimensionTests,
    TimeToQualityFirstPassageTests,
    TimeToQualityOptionTests,
    TimeToQualityPreregistrationTests,
    TimeToQualityRunAnalysisTests,
    TimeToQualityUnigramRelativeTests,
)

# Reproducibility: Set random seeds
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass

if __name__ == "__main__":
    unittest.main()

__all__ = [
    "AnalysisPlanCoverageTests",
    "ApplyBlindLabelsTests",
    "ArtifactManifestTests",
    "BlindAnalysisPlanTests",
    "BlindMappingLoadTests",
    "BlindingRoundTripTests",
    "BlindingStatusReportTests",
    "CleaningAblationAnalysisTests",
    "CleaningAblationArmTests",
    "CleaningAblationCliErrorTests",
    "CleaningAblationCliWiringTests",
    "CleaningAblationFactorKeysTests",
    "CleaningAblationPlanTests",
    "CleaningDeletionRecordTests",
    "CliWiringTests",
    "ComparisonAnalysisExtensionTests",
    "CoreModelTests",
    "CostEfficiencyTests",
    "CostModelTests",
    "CrossMetricConsistencyTests",
    "CurveMeanMetricTests",
    "DataMethodologyTests",
    "DataMethodologyWiringTests",
    "DataPlanTests",
    "DesignPreflightTests",
    "DesignPreparationTests",
    "DesignPreparationTestsPart2",
    "DesignPreparationTestsPart3",
    "DesignPreparationTestsPart5",
    "DesignPreparationTestsPart6",
    "DesignPreparationTestsPart7",
    "DocWeightingTests",
    "EdgeCaseRegressionTests",
    "EdgeCaseRegressionTestsPart2",
    "EnvironmentSnapshotTests",
    "ExampleConsistencyTests",
    "ExtrapolationRiskTests",
    "GroupClusterRegressionTests",
    "HierarchicalMultiplicityTests",
    "HolmAdjustTests",
    "MetaAnalysisExtensionTests",
    "NearDuplicateDataTests",
    "NegativeControlTests",
    "NumericalScaleTests",
    "ParetoFrontierExtensionTests",
    "PreregistrationTests",
    "ProcessTests",
    "ReportIntegrationTests",
    "ReproducibilityTests",
    "ResultVerdictTests",
    "ResultsAnalysisDiagnosticsTests",
    "RoutingSpecializationFdrTests",
    "RoutingTests",
    "RunAuditTests",
    "SchemaStructureTests",
    "SequentialAnalysisTests",
    "StatisticsTests",
    "StripSweepArgsExtraFlagsTests",
    "TestLedgerEnvironmentTests",
    "TimeToQualityAggregateIntegrationTests",
    "TimeToQualityCliWiringTests",
    "TimeToQualityCoverageDimensionTests",
    "TimeToQualityFirstPassageTests",
    "TimeToQualityOptionTests",
    "TimeToQualityPreregistrationTests",
    "TimeToQualityRunAnalysisTests",
    "TimeToQualityUnigramRelativeTests",
    "UnblindAnalysisTests",
    "WindowSizeSensitivityTests",
    "_DesignPreparationTestsBase",
]
