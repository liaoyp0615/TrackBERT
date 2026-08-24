{
    //==================== 配置 ====================
    std::string rootfile = "ana.root";
    std::string treename = "eff";

    double xmin = 0.0;
    double xmax = 52.0;
    int nbins = 13;

    std::string out_png1 = "eff_decay.png";
    std::string out_png2 =  "eff_stat.png";
    std::string out_txt  =  "eff_data.txt";
    bool use_barrel = false; // 是否只使用barrel区域的truth decay length

    // std::string out_png1 = "eff_decay_barrel.png";
    // std::string out_png2 =  "eff_stat_barrel.png";
    // std::string out_txt  =  "eff_data_barrel.txt";
    // bool use_barrel = true; // 是否只使用barrel区域的truth decay length

    //============ Example::: ML fake数据 (13 points) ============
    double ml_x[13]    = {2,6,10,14,18,22,26,30,34,38,42,46,50};
    double ml_eff_rec[13]  = {0.935,0.947,0.932,0.924,0.946,0.932,0.901,0.901,0.893,0.775,0.823,0.938,0.746};
    double ml_eff_tru[13]  = {0.943,0.972,0.986,0.986,0.995,0.996,1.000,1.000,1.000,1.000,1.000,1.000,1.000};
    double ml_eff[13]  = {};
    double ml_N[13]    = {4376,1298,580,316,221,138,78,43,35,16,13,4,8};
    double ml_ex[13]   = {0,0,0,0,0,0,0,0,0,0,0,0,0};
    double ml_ey[13]   = {};
    for(int i=0; i<13; i++){
        // double eff = ml_eff_rec[i] / ml_eff_tru[i];
        double eff = ml_eff_rec[i];
        int N = ml_N[i];
        double err = std::sqrt( eff*(1.0 - eff)/N );
        ml_eff[i] = eff;
        ml_ey[i] = err;
    }

    //============ Example::: ML fake数据 (13 points) ============
    double ml_bar_x[13]    = {2,6,10,14,18,22,26,30,34,38,42,46,50};
    double ml_bar_eff_rec[13]  = {0.955,0.961,0.939,0.939,0.940,0.942,0.911,0.897,0.922,0.756,0.743,0.944,0.680};
    double ml_bar_eff_tru[13]  = {0.996,0.998,0.999,0.999,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000};
    double ml_bar_eff[13]  = {};
    double ml_bar_N[13]    = {2066,1032,517,286,212,133,78,42,35,16,13,4,8};
    double ml_bar_ex[13]   = {0,0,0,0,0,0,0,0,0,0,0,0,0};
    double ml_bar_ey[13]   = {};
    for(int i=0; i<13; i++){
        // double eff = ml_bar_eff_rec[i] / ml_bar_eff_tru[i];
        double eff = ml_bar_eff_rec[i];
        int N = ml_bar_N[i];
        double err = std::sqrt( eff*(1.0 - eff)/N );
        ml_bar_eff[i] = eff;
        ml_bar_ey[i] = err;
    }

    TGraphErrors* grML = new TGraphErrors(13, ml_x, ml_eff, ml_ex, ml_ey);
    grML->SetMarkerStyle(21);
    grML->SetMarkerColor(kRed);
    grML->SetMarkerSize(1.5);
    grML->SetLineColor(kRed);

    TGraphErrors* grML_bar = new TGraphErrors(13, ml_bar_x, ml_bar_eff, ml_bar_ex, ml_bar_ey);
    grML_bar->SetMarkerStyle(21);
    grML_bar->SetMarkerColor(kRed);
    grML_bar->SetMarkerSize(1.5);
    grML_bar->SetLineColor(kRed);

    //==================== 打开文件读取Tree ====================
    TFile* f = TFile::Open(rootfile.c_str());
    if(!f || f->IsZombie()){
        std::cerr<<"Cannot open "<<rootfile<<std::endl;
        return;
    }
    TTree* tree = (TTree*) f->Get(treename.c_str());
    if(!tree){
        std::cerr<<"Cannot get TTree "<<treename<<std::endl;
        f->Close();
        return;
    }

    double truth_decay_xy_length;
    double truth_decay_length;
    Int_t truth_track_number;
    Int_t rec_track_number;
    Int_t is_barrel;

    tree->SetBranchAddress("truth_decay_xy_length", &truth_decay_xy_length);
    tree->SetBranchAddress("truth_decay_length", &truth_decay_length);
    tree->SetBranchAddress("truth_track_number", &truth_track_number);
    tree->SetBranchAddress("rec_track_number", &rec_track_number);
    tree->SetBranchAddress("is_barrel", &is_barrel);

    std::vector<double> sum_eff(nbins,0.0);
    std::vector<int>    nent(nbins,0);

    Long64_t nEvt = tree->GetEntries();
    for(Long64_t i=0; i<nEvt; i++){
        tree->GetEntry(i);
        if(truth_track_number <= 0) continue;
        if(use_barrel && is_barrel != 2) continue; // 如果只使用barrel区域的truth decay length, 则要求两个pi都在barrel区域

        double ev_eff = double(rec_track_number)/double(truth_track_number);

        double x = truth_decay_length;
        if(x < xmin || x >= xmax) continue;
        int ibin = int( (x - xmin)/(xmax - xmin)*nbins );
        if(ibin <0 || ibin >= nbins) continue;

        sum_eff[ibin]  += ev_eff;
        nent[ibin]     += 1;
    }

    //==================== 二项式误差 binomial_err = sqrt(eff*(1-eff)/N) ====================
    std::vector<double> xc, yeff, yerr, nbin;
    double binw = (xmax - xmin)/nbins;
    for(int ib=0; ib<nbins; ib++){
        double xcenter = xmin + binw*(ib + 0.5);
        int N = nent[ib];
        if(N <=0 ) continue;

        double mean  = sum_eff[ib]/N;
        double err = std::sqrt( mean*(1.0 - mean)/N );

        xc.push_back(xcenter);
        yeff.push_back(mean);
        yerr.push_back(err);
        nbin.push_back(N);
    }

    int npoints = xc.size();
    TGraphErrors* gr = new TGraphErrors(npoints, &xc[0], &yeff[0], nullptr, &yerr[0]);
    gr->SetMarkerStyle(20);
    gr->SetMarkerColor(kBlack);
    gr->SetMarkerSize(1.5);
    gr->SetLineColor(kBlack);

    //==================== Plot1: eff vs decay length ====================
    TCanvas* c1 = new TCanvas("c1","",1200,800);
    c1->SetMargin(0.15,0.05,0.15,0.05);
    gr->SetTitle("K_{S}^{0} reconstruction efficiency;truth_decay_length [cm];efficiency");
    if(use_barrel) gr->GetYaxis()->SetTitle("efficiency (barrel only)");
    else gr->GetYaxis()->SetTitle("efficiency (full)");
    gr->GetYaxis()->SetRangeUser(0,1.05);
    gr->Draw("AP");
    if(use_barrel) grML_bar->Draw("P same");
    else grML->Draw("P same");

    TLegend* leg1 = new TLegend(0.22,0.20,0.48,0.37);
    leg1->AddEntry(gr,"Traditional reco","ep");
    if(use_barrel) leg1->AddEntry(grML_bar,"ML prediction","ep");
    else leg1->AddEntry(grML,"ML prediction","ep");
    leg1->Draw();

    c1->SaveAs(out_png1.c_str());

    //==================== Plot2: 上下子图  eff + bin entries ====================
    TCanvas* c2 = new TCanvas("c2","",1200,1100);
    c2->Divide(1,2,0,0.02);

    // pad1 efficiency
    c2->cd(1);
    gPad->SetMargin(0.15,0.05,0.02,0.02);
    gr->Draw("AP");
    gr->GetYaxis()->SetRangeUser(0,1.05);
    gr->SetTitle("K_{S}^{0} reconstruction efficiency;;efficiency");
    if(use_barrel) gr->GetYaxis()->SetTitle("efficiency (barrel only)");
    else gr->GetYaxis()->SetTitle("efficiency (full)");
    if(use_barrel) grML_bar->Draw("P same");
    else grML->Draw("P same");
    TLegend* leg2 = new TLegend(0.22,0.20,0.48,0.37);
    leg2->AddEntry(gr,"Traditional reco","ep");
    if(use_barrel) leg2->AddEntry(grML_bar,"ML prediction","ep");
    else leg2->AddEntry(grML,"ML prediction","ep");
    leg2->Draw();
    gPad->SetGrid(1,1);

    // pad2 bin entries
    c2->cd(2);
    gPad->SetMargin(0.15,0.05,0.12,0.02);
    TH1D* h_ent = new TH1D("h_ent","",nbins,xmin,xmax);
    for(int ib=0;ib<nbins;ib++){
        h_ent->SetBinContent(ib+1, nent[ib]);
    }
    h_ent->SetLineColor(kBlue);
    h_ent->SetLineWidth(2);
    h_ent->SetXTitle("truth_decay_length [cm]");
    h_ent->SetYTitle("Entries per bin");
    h_ent->Draw("HIST");
    gPad->SetGrid(1,1);

    c2->SaveAs(out_png2.c_str());

    //==================== 输出文本文件 ====================
    std::ofstream fout(out_txt);
    fout<<"# decay_length[cm]    eff       binomial_err    entries_per_bin\n";
    std::cout<<"\n============================================================\n";
    std::cout<<"decay_len[cm]      eff         bin_err       entries\n";
    std::cout<<"------------------------------------------------------------\n";

    for(size_t ip=0; ip<xc.size(); ip++){
        fout<<Form("%8.4f   %10.6f   %10.6f   %6.0f\n", xc[ip],yeff[ip],yerr[ip],nbin[ip]);
        std::cout<<Form("%8.4f   %10.6f   %10.6f   %6.0f\n", xc[ip],yeff[ip],yerr[ip],nbin[ip]);
    }
    fout.close();

    std::cout<<"\n===== Done =====\n";
    std::cout<<" "<<out_png1<<"\n "<<out_png2<<"\n "<<out_txt<<std::endl;

    f->Close();
}




/// ML results:

// centers = [2,6,10,14,18,22,26,30,34,38,42,46,50] // decay_length_xy
// N = [4376,1298,580,316,221,138,78,43,35,16,13,4,8]
// pred_trk_eff = [0.935,0.947,0.932,0.924,0.946,0.932,0.901,0.901,0.893,0.775,0.823,0.938,0.746]
// pred_trk_pur = [0.935,0.947,0.931,0.920,0.943,0.927,0.905,0.876,0.888,0.730,0.790,0.710,0.502]
// pred_evt_eff = [0.707,0.830,0.898,0.905,0.955,0.957,0.987,0.884,0.943,0.625,0.769,0.500,0.250]
